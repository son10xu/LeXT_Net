"""LeXT-Net v2 EGV2 Fold 1. Run with torchrun --standalone --nproc_per_node=2 --module src.kaggle.train config.json."""
import os,sys,json,time,math,shutil
from datetime import timedelta
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from src.models.leXT_net import TCNTrunk12UNetHeadsExtendedFast,CombinedLoss

SEED=42
GLOBAL_BATCH=32
EPOCHS=100
def build():
    return TCNTrunk12UNetHeadsExtendedFast(input_size=3,output_size=12,
        trunk_feat_ch=256,trunk_layers=8,trunk_k=9,trunk_pdrop=.1,
        use_temporal_gate=True,gate_win=9,head_base=64,head_pdrop=0.,
        limb_depth=1,chest_depth=3)

def criterion():
    return CombinedLoss(w_mae=.70,w_pcc=.25,w_cons=.05,w_smooth=.02,ramp_epochs=20)

def optimizer(model):
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    warm=torch.optim.lr_scheduler.LinearLR(opt,start_factor=.1,total_iters=5)
    cos=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS-5,eta_min=1e-6)
    return opt,torch.optim.lr_scheduler.SequentialLR(opt,[warm,cos],milestones=[5])

def shard(n,epoch,rank,world,dev):
    # Identical permutation across ranks, disjoint slices including the short final batch.
    assert n%world==0 and GLOBAL_BATCH%world==0
    g=torch.Generator(device=dev).manual_seed(SEED+epoch)
    return torch.randperm(n,device=dev,generator=g).view(-1,world)[:,rank].contiguous()

def data(path,dev):
    y=torch.from_numpy(np.load(path)).to(dev)
    assert y.shape[1:]==(1000,12) and torch.isfinite(y).all()
    return y[:,:,[0,1,7]].contiguous(),y

def save(obj,path):
    tmp=path.with_suffix('.partial')
    torch.save(obj,tmp)
    os.replace(tmp,path)

@torch.no_grad()
def validate(model,xy,rank,world,dev):
    model.eval()
    x,y=xy
    total=torch.zeros(2,dtype=torch.float64,device=dev)
    for a,b in zip(x[rank::world].split(16),y[rank::world].split(16)):
        p=model(a)[:,:,[6,8,9,10,11]]
        t=b[:,:,[6,8,9,10,11]]
        p=p-p.mean(1,keepdim=True)
        t=t-t.mean(1,keepdim=True)
        den=p.norm(dim=1)*t.norm(dim=1)
        good=den>1e-12
        total[0]+=torch.where(good,(p*t).sum(1)/den,0.).double().sum()
        total[1]+=good.sum()
    dist.all_reduce(total)
    if total[1].item()==0:raise RuntimeError('No defined validation PCC')
    return (total[0]/total[1]).item()

def run(cfg,smoke=False):
    local=int(os.environ['LOCAL_RANK'])
    gpu=not smoke
    dev=torch.device('cuda',local) if gpu else torch.device('cpu')
    if gpu:torch.cuda.set_device(dev)
    dist.init_process_group('nccl' if gpu else 'gloo',timeout=timedelta(minutes=30))
    rank,world=dist.get_rank(),dist.get_world_size()
    assert world==2
    try:
        train(cfg,dev,rank,world,smoke)
    finally:
        dist.destroy_process_group()

def train(cfg,dev,rank,world,smoke):
    out=Path(cfg['out']);cache=Path(cfg['cache'])
    out.mkdir(parents=True,exist_ok=True)
    gpu=dev.type=='cuda'
    torch.backends.cudnn.benchmark=True
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(SEED);np.random.seed(SEED)
    x,y=data(cache/'train.npy',dev)
    val=data(cache/'val.npy',dev) if cfg['mode']=='MATCHED' else None
    if not smoke:
        assert len(x)==(15876 if val else 17646)
        assert val is None or len(val[0])==1770
    # The original run constructs a temporary model to count parameters first.
    count=sum(p.numel() for p in build().parameters() if p.requires_grad)
    model=build().to(dev)
    opt,sch=optimizer(model)
    scaler=torch.amp.GradScaler('cuda',enabled=gpu)
    # The depth-3 head registers dormant blocks. Static DDP handles fixed unused parameters.
    net=DDP(model,device_ids=[dev.index] if gpu else None,static_graph=True,
            gradient_as_bucket_view=True,broadcast_buffers=False)
    run_id={k:cfg[k] for k in ('mode','manifest','source_hash')}
    run_id.update(seed=SEED,epochs=EPOCHS,batch=GLOBAL_BATCH,world=world,smoke=smoke)
    history=[];best=-float('inf');start=0
    if cfg.get('resume'):
        path=Path(cfg['resume'])
        ck=torch.load(path,map_location='cpu',weights_only=True)
        if ck['run_id']!=run_id:raise ValueError('Resume protocol mismatch')
        model.load_state_dict(ck['model'],strict=True)
        opt.load_state_dict(ck['optimizer']);sch.load_state_dict(ck['scheduler'])
        scaler.load_state_dict(ck['scaler'])
        start=ck['epoch'];history=ck['history'];best=ck['best']
        if rank==0 and val and path.parent.resolve()!=out.resolve():
            src=path.parent/'best.pth'
            if not src.exists():raise FileNotFoundError('Attach best.pth next to last.pt for MATCHED')
            shutil.copyfile(src,out/'best.pth')
        del ck
    elif (out/'last.pt').exists():
        raise RuntimeError('Set RESUME to last.pt or use a new output folder')
    dist.barrier()
    crit=criterion().to(dev)
    steps=math.ceil(len(x)/GLOBAL_BATCH)
    if rank==0:print('LeXT-Net v2 | EGV2 | Fold 1 |',count,'parameters |',len(x),'ECGs |',steps,'steps/epoch',flush=True)
    started=time.monotonic()
    for epoch in range(start,EPOCHS if not smoke else cfg['limit']):
        net.train()
        # Epoch-specific dropout seeds also work when resuming on a fresh machine.
        torch.manual_seed(SEED+1000*(epoch+1)+rank)
        order=shard(len(x),epoch,rank,world,dev)
        stats=torch.zeros(3,device=dev,dtype=torch.float64)
        lr=opt.param_groups[0]['lr']
        before=time.monotonic()
        for i,ix in enumerate(order.split(GLOBAL_BATCH//world),1):
            a,b=x.index_select(0,ix),y.index_select(0,ix)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type,dtype=torch.float16,enabled=gpu):
                loss=crit(net(a),b,epoch=epoch)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(opt);scaler.update()
            stats[0]+=loss.detach().double()*len(ix)
            stats[1]+=len(ix);stats[2]+=(~torch.isfinite(norm)).double()
            if rank==0 and (i==25 or i%100==0):
                elapsed=time.monotonic()-before
                print(f'Epoch {epoch+1} | {i}/{steps} | loss {loss.item():.5f} | ETA epoch {elapsed*(steps-i)/i:.0f}s',flush=True)
        dist.all_reduce(stats)
        if stats[1].item()!=len(x) or not torch.isfinite(stats[0]) or stats[2].item()>=world*steps:
            raise RuntimeError(f'Invalid training statistics: {stats}')
        sch.step()
        score=validate(model,val,rank,world,dev) if val else None
        improved=score is not None and score>best
        if improved:best=score
        if rank==0:
            row=dict(epoch=epoch+1,lr=lr,loss=(stats[0]/stats[1]).item(),val_pcc=score,
                     skipped_steps=int(stats[2].item()/world),seconds=round(time.monotonic()-before,2),
                     peak_mib=round(torch.cuda.max_memory_allocated(dev)/2**20) if gpu else 0)
            history.append(row)
            if improved:save(model.state_dict(),out/'best.pth')
            save(dict(run_id=run_id,epoch=epoch+1,model=model.state_dict(),optimizer=opt.state_dict(),
                 scheduler=sch.state_dict(),scaler=scaler.state_dict(),history=history,best=best),out/'last.pt')
            (out/'history.json').write_text(json.dumps(history,indent=2))
            eta=(time.monotonic()-started)/(epoch+1-start)*(EPOCHS-epoch-1)/60
            print(row,f'ETA {eta:.1f} min',flush=True)
        dist.barrier()
    if rank==0 and not smoke:
        save(model.state_dict(),out/'fold1.pth')
        (out/'history.json').write_text(json.dumps(history,indent=2))

if __name__=='__main__':
    run(json.loads(Path(sys.argv[1]).read_text()))
