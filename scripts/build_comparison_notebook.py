#!/usr/bin/env python3
"""Generate exactly 12 executable cells with hash-verified source snapshots."""
import argparse
import base64
import io
import json
import hashlib
import subprocess
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--dual-root',type=Path,required=True);a=p.parse_args()
    files={}
    for f in (a.dual_root/'src').rglob('*.py'):files['dual/'+str(f.relative_to(a.dual_root))]=f.read_bytes()
    for directory in ('src','configs','ecg_comparison'):
        for f in (ROOT/directory).rglob('*.py'):files['lext/'+str(f.relative_to(ROOT))]=f.read_bytes()
    for f in (ROOT/'scripts').glob('*.py'):
        if f.name!='build_comparison_notebook.py':files['lext/scripts/'+f.name]=f.read_bytes()
    for f in (ROOT/'tests').glob('*.py'):files['lext/tests/'+f.name]=f.read_bytes()
    hashes={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for key,value in sorted(files.items()):z.writestr(key,value)
    payload=base64.b64encode(buf.getvalue()).decode()
    refs={name:subprocess.check_output(['git','-C',str(path),'rev-parse','origin/main'],text=True).strip()
          for name,path in [('dual',a.dual_root),('lext',ROOT)]}
    codes=[]
    codes.append('''# Cell 1 — Cấu hình; chạy TUNING trước, FINAL_REFIT trong một output mới.
from pathlib import Path
import os, sys, json, subprocess, shutil
TRAIN_MODE = "pretrained"  # "FROM_SCRATCH" cho ablation
SPLIT_PROTOCOL = "lext"
FOLD = 1  # 1..5
PHASE = "TUNING"  # đổi FINAL_REFIT sau khi chốt số epoch bằng validation
EPOCHS = 10
ENCODER_LR, DECODER_LR = 1e-5, 1e-4
ORIGINAL_LOSSES = dict(lambda_time=2.0, lambda_peak=1.5, peak_alpha=2.0,
    lambda_freq=25.0, lambda_diff=5.0, lambda_mse=3.0, lambda_phys=0.5,
    lambda_amp=0.05, amp_eps=1e-6)
LAMBDA_AMP = 0.05
BATCH_PER_GPU, GRAD_ACCUM, NUM_GPUS = 2, 2, 2
FREEZE_EPOCHS, PRECISION = 2, "fp16"
MAX_SESSION_SECONDS = 10.5 * 3600  # giới hạn phần training; chừa thời gian cache/evaluation
DATA_ROOT = Path("/kaggle/input/ptbxl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
SPLITS_ZIP = Path("/kaggle/input/lext-splits/lext_splits.zip")
CHECKPOINT_INPUT = ""  # /kaggle/input/.../Part17.pt; KHÔNG dùng best fine-tune cũ
PART17_DRIVE_URL = ""  # chỉ link pretrained Part17 đã xác minh, không dùng link continuation cũ
PART17_SHA256 = ""  # khuyến nghị bắt buộc pin; cần khi checkpoint thiếu metadata Part17
PART17_PROVENANCE = ""  # nguồn xác minh CODE-15% Part17 tương ứng SHA256
RESUME_CHECKPOINT = ""  # last.pt của đúng phase/fold/protocol; giữ EPOCHS tổng
LEXT_WEIGHT_INPUT = ""  # folder EGV2/leXT-netv2 có fold1.pth nếu clone không kèm weights
RUN_FINAL_TEST = False  # chỉ bật sau FINAL_REFIT hoàn tất
RETROSPECTIVE = False  # báo riêng target-scaled LeXT nếu cần
WORK = Path("/kaggle/working")
DUAL, LEXT = WORK/"ecg_dual", WORK/"lext_net"
SPLITS = WORK/"lext_splits"
OUTPUT_ROOT = WORK/"dual_10s"/("tuning/results" if PHASE=="TUNING" else "results")
OUTPUT = OUTPUT_ROOT/f"fold{FOLD}"
assert TRAIN_MODE in ("pretrained","FROM_SCRATCH") and PHASE in ("TUNING","FINAL_REFIT")
assert FOLD in range(1,6) and LAMBDA_AMP==0.05
assert not RUN_FINAL_TEST or PHASE=="FINAL_REFIT"
''')
    codes.append('''# Cell 2 — Clone pinned repositories, install dependencies, apply complete verified files.
subprocess.run([sys.executable,"-m","pip","install","-q","wfdb","scipy","pandas",
    "matplotlib","scikit-learn","scikit-image","openpyxl","gdown","nbformat"],check=True)
import torch, hashlib, base64, io, zipfile
assert torch.cuda.is_available() and torch.cuda.device_count()>=NUM_GPUS
''' + f'REFS = {refs!r}\nSOURCE_HASHES = {hashes!r}\nSOURCE_ZIP_BASE64 = {payload!r}\n' + '''for name,url,path in [("dual","https://github.com/son10xu/3to12lead_ecg.git",DUAL),
                      ("lext","https://github.com/rtekin-lab/LeXT_Net.git",LEXT)]:
    if not path.exists():
        subprocess.run(["git","clone",url,str(path)],check=True)
        subprocess.run(["git","-C",str(path),"checkout","--detach",REFS[name]],check=True)
    actual=subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD"],text=True).strip()
    assert actual==REFS[name], f"Unexpected checkout {path}; use a clean Kaggle session"
with zipfile.ZipFile(io.BytesIO(base64.b64decode(SOURCE_ZIP_BASE64))) as z:
    for rel in z.namelist():
        contents=z.read(rel)
        assert hashlib.sha256(contents).hexdigest()==SOURCE_HASHES[rel]
        prefix,relative=rel.split("/",1)
        root=DUAL if prefix=="dual" else LEXT
        dest=(root/relative).resolve()
        assert dest.is_relative_to(root.resolve())
        compile(contents,str(dest),"exec")
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(contents)
sys.path.insert(0,str(LEXT))
from ecg_comparison.dual import import_dual
import_dual(DUAL)
os.environ["MPLCONFIGDIR"]=str(WORK/"mpl_cache")
print("Snapshot hashes verified; native model/loss unchanged. GPUs:",[torch.cuda.get_device_name(i) for i in range(NUM_GPUS)])
''')
    codes.append('''# Cell 3 — Part17 input/download. Không upload; không lấy optimizer pretraining.
CHECKPOINT = None
if TRAIN_MODE=="pretrained" and not RESUME_CHECKPOINT:
    if CHECKPOINT_INPUT:
        CHECKPOINT=Path(CHECKPOINT_INPUT)
    elif PART17_DRIVE_URL:
        import gdown
        CHECKPOINT=WORK/"pretrained_code15_part17.pt"
        assert not CHECKPOINT.exists(), "Dùng CHECKPOINT_INPUT để tái sử dụng file đã xác minh"
        assert shutil.disk_usage(WORK).free>3*2**30
        pending=CHECKPOINT.with_suffix(".download")
        assert gdown.download(url=PART17_DRIVE_URL,output=str(pending),fuzzy=True,quiet=False)
        probe=torch.load(pending,map_location="cpu",weights_only=True,mmap=True)
        assert isinstance(probe.get("model"),dict);del probe
        pending.rename(CHECKPOINT)
    else:
        raise ValueError("Điền CHECKPOINT_INPUT hoặc PART17_DRIVE_URL cho pretrained Part17")
    assert CHECKPOINT.is_file()
if RESUME_CHECKPOINT: assert Path(RESUME_CHECKPOINT).is_file()
''')
    codes.append('''# Cell 4 — Dữ liệu PTB-XL đầy đủ cả records100 và records500; manifest cố định.
assert (DATA_ROOT/"ptbxl_database.csv").is_file()
assert (DATA_ROOT/"records100").is_dir() and (DATA_ROOT/"records500").is_dir()
assert SPLITS_ZIP.is_file()
with zipfile.ZipFile(SPLITS_ZIP) as z:
    assert z.testzip() is None
    for info in z.infolist():
        dest=(WORK/info.filename).resolve()
        assert dest.is_relative_to(SPLITS.resolve()), info.filename
        assert ((info.external_attr>>16)&0o170000)!=0o120000
    z.extractall(WORK)
from ecg_comparison.splits import load_manifest,sha256
FRAMES,MANIFEST_HASH=load_manifest(SPLITS)
''')
    codes.append('''# Cell 5 — Kiểm tra toàn bộ 5 fold, metadata/hash/cache; không đọc waveform test.
summary=json.loads((SPLITS/"split_summary.json").read_text())
assert sha256(DATA_ROOT/"ptbxl_database.csv")==summary["metadata_sha256"]
assert summary["dataset_version"]=="PTB-XL-1.0.3"
for split in ("train","inner_train","val","test"):
    frame=FRAMES[f"fold{FOLD}/{split}.csv"]
    print(split, len(frame),"ECGs",frame.patient_id.nunique(),"patients",len(frame),"expected windows")
assert shutil.disk_usage(WORK).free>10*2**30, "Chừa dung lượng cache + atomic checkpoints"
print("Manifest",MANIFEST_HASH,"— không chứng minh manifest checkpoint tác giả trùng tuyệt đối")
''')
    codes.append('''# Cell 6 — Audit checkpoint và architecture trước khi train.
from ecg_comparison.dual import inspect_pretrained,make_config,make_model,load_student
AUDIT=None
if CHECKPOINT:
    probe,AUDIT=inspect_pretrained(CHECKPOINT,PART17_SHA256,PART17_PROVENANCE)
    probe_model=make_model(make_config({}))
    load_student(probe_model,probe)
    del probe,probe_model
elif RESUME_CHECKPOINT:
    probe=torch.load(RESUME_CHECKPOINT,map_location="cpu",weights_only=True,mmap=True)
    assert probe.get("comparison_version")==1 and probe["config"]["valid_length"]==4000
    assert probe["config"]["phase"]==PHASE and probe["config"]["fold"]==FOLD
    AUDIT=probe["pretrained_provenance"]
    print("Resume epoch",probe["epoch"],"next batch",probe["next_batch"],"global step",probe["global_step"])
    del probe
else:
    print("FROM_SCRATCH: Student encoder+decoder; no Teacher/EMA")
''')
    codes.append('''# Cell 7 — FinetuneConfig, exact weights -> criterion -> backward.
from ecg_comparison.dual import make_loss
cfg=make_config(dict(split_protocol=SPLIT_PROTOCOL,fold=FOLD,phase=PHASE,train_mode=TRAIN_MODE,
    splits_dir=str(SPLITS),manifest_hash=MANIFEST_HASH,dataset_version="PTB-XL-1.0.3",
    data_root=str(DATA_ROOT),cache_dir=str(WORK/"lext_cache"),output_root=str(OUTPUT_ROOT),
    experiment_name=f"fold{FOLD}",epochs=EPOCHS,batch_size=BATCH_PER_GPU,grad_accum_steps=GRAD_ACCUM,
    freeze_encoder_epochs=FREEZE_EPOCHS,precision=PRECISION,num_workers=2,device="auto",
    learning_rate=DECODER_LR,encoder_lr_scale=ENCODER_LR/DECODER_LR,
    valid_length=4000,signal_length=4096,observed_leads=["I","II","V2"],derive_limb_leads=True,
    init_checkpoint=str(CHECKPOINT) if CHECKPOINT else None,
    pretrained_sha256=PART17_SHA256,pretrained_provenance=PART17_PROVENANCE,
    resume=bool(RESUME_CHECKPOINT),checkpoint_path=RESUME_CHECKPOINT or None,
    max_session_seconds=MAX_SESSION_SECONDS,**ORIGINAL_LOSSES))
assert cfg.lambda_amp==0.05 and make_loss(cfg).lambda_amp==0.05
assert cfg.resume or not any((OUTPUT/"checkpoints"/n).exists() for n in ("best.pt","last.pt"))
OUTPUT.mkdir(parents=True,exist_ok=True)
CONFIG_PATH=OUTPUT/"kaggle_config.json";cfg.save_json(CONFIG_PATH)
print(json.dumps(cfg.to_dict(),indent=2))
print("Physics coefficient in config=0.5; original loss disables residual when derive_limb_leads=True.")
''')
    codes.append('''# Cell 8 — Unit tests + real training ECG forward/backward, no optimizer update.
env=os.environ.copy()
env.update(PYTHONPATH=str(LEXT)+os.pathsep+str(DUAL/"src"),ECG_DUAL_ROOT=str(DUAL),
           OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",PYTHONUNBUFFERED="1")
subprocess.run([sys.executable,"-m","unittest","discover","-s",str(LEXT/"tests"),
                "-p","test_lext*.py","-v"],cwd=LEXT,env=env,check=True)
subprocess.run([sys.executable,str(LEXT/"scripts/smoke_lext_dual.py"),
    "--dual-root",str(DUAL),"--config",str(CONFIG_PATH)],cwd=LEXT,env=env,check=True)
torch.cuda.empty_cache()
''')
    codes.append('''# Cell 9 — DDP 2xT4. Rank 0 atomic save; log raw + weighted losses mỗi 50 batch.
env.update(CUDA_VISIBLE_DEVICES=",".join(map(str,range(NUM_GPUS))),DDP_TIMEOUT_MINUTES="120",
           TORCH_NCCL_ASYNC_ERROR_HANDLING="1")
cmd=[sys.executable,"-m","torch.distributed.run","--standalone",f"--nproc_per_node={NUM_GPUS}",
     "--module","ecg_comparison.train","--dual-root",str(DUAL),"--config",str(CONFIG_PATH)]
with (OUTPUT/"train_console.log").open("a",buffering=1) as log:
    process=subprocess.Popen(cmd,cwd=LEXT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in process.stdout:
        print(line,end="");log.write(line)
    code=process.wait()
assert code==0,f"Training failed ({code}); inspect train_console.log"
''')
    codes.append('''# Cell 10 — Validation/checkpoints; TUNING không đánh giá test.
last=OUTPUT/"checkpoints/last.pt"
ck=torch.load(last,map_location="cpu",weights_only=True,mmap=True)
COMPLETE=ck["epoch"]==EPOCHS and ck["next_batch"]==0
print("Complete:",COMPLETE,"epoch:",ck["epoch"],"next batch:",ck["next_batch"])
print(json.dumps(ck["history"],indent=2));del ck
if not COMPLETE:
    print("Phiên mới: đặt RESUME_CHECKPOINT tới last.pt; giữ phase, fold, EPOCHS, batch/accum.")
if PHASE=="TUNING":
    print("Chốt hyperparameters/epochs bằng val; chạy lại từ cell 1 với FINAL_REFIT, RESUME_CHECKPOINT rỗng.")
else:
    assert not (OUTPUT/"checkpoints/best.pt").exists(), "FINAL_REFIT chỉ dùng last.pt"
''')
    codes.append('''# Cell 11 — Export predictions và paired evaluation chỉ sau fixed-epoch FINAL_REFIT.
if RUN_FINAL_TEST:
    assert PHASE=="FINAL_REFIT" and COMPLETE
    weights=LEXT/"results/weights/ptbxl/EGV2/leXT-netv2"
    if LEXT_WEIGHT_INPUT:
        weights.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(Path(LEXT_WEIGHT_INPUT)/f"fold{FOLD}.pth",weights/f"fold{FOLD}.pth")
    assert (weights/f"fold{FOLD}.pth").is_file(), "Attach matching EGV2 fold checkpoint"
    cmd=[sys.executable,str(LEXT/"scripts/evaluate_lext_comparison.py"),"--dual-root",str(DUAL),
         "--lext-root",str(LEXT),"--config",str(CONFIG_PATH),"--checkpoint",str(last)]
    if RETROSPECTIVE:cmd.append("--retrospective")
    subprocess.run(cmd,cwd=LEXT,env=env,check=True)
else:
    print("Test chưa chạy. Không dùng test để chọn cấu hình/checkpoint.")
''')
    codes.append('''# Cell 12 — Đóng gói metadata/results; không nhân bản checkpoint vào ZIP, không upload.
archive=WORK/f"ecg_dual_lext_fold{FOLD}_10s_{PHASE.lower()}_reports.zip"
assert shutil.disk_usage(WORK).free>512*2**20
with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
    for file in OUTPUT.rglob("*"):
        if file.is_file() and file.suffix!=".pt":z.write(file,str(Path(f"fold{FOLD}")/file.relative_to(OUTPUT)))
    for file in SPLITS.rglob("*"):
        if file.is_file():z.write(file,str(Path("lext_splits")/file.relative_to(SPLITS)))
from IPython.display import display,FileLink
display(FileLink(str(archive)))
for file in (OUTPUT/"checkpoints").glob("*.pt"):display(FileLink(str(file)))
print("Lưu Kaggle Output để giữ last.pt trước khi hết phiên; không upload Google Drive.")
''')
    cells=[{'cell_type':'markdown','metadata':{},'source':[
        '# ECG Dual ↔ LeXT-Net v2 EGV2 — PTB-XL Fold 1\n',
        '12 code cells. Source snapshots được hash-check; không thay đổi encoder/decoder/loss. ',
        'Primary: morphology, precordial_5, từng ECG/lead. LeXT context 10s; Dual model context 10s ',
        '(filter zero-phase dùng 10s). Không tuyên bố đầu vào hoàn toàn giống nhau. ',
        'Part17 phải được xác minh; notebook không dùng checkpoint continuation. ',
        'Không có kết quả thực nghiệm được nhúng.']}]
    for i,code in enumerate(codes):
        compile(code,f'cell{i+1}','exec')
        cells.append({'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],
                      'id':f'ecg-cell-{i+1:02d}','source':code.splitlines(keepends=True)})
    cells[0]['id']='ecg-introduction'
    notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3.11'},'source_revisions':refs},'nbformat':4,'nbformat_minor':5}
    (ROOT/'ecg_dual_lext_fold1_finetune.ipynb').write_text(json.dumps(notebook,ensure_ascii=False,indent=1))
    (ROOT/'comparison_source_sha256.json').write_text(json.dumps(hashes,indent=2))
    print('Wrote notebook with 12 code cells, source snapshot:',len(buf.getvalue()),'bytes')

if __name__=='__main__':main()
