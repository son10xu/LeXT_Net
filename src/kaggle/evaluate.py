"""Use the original LeXT metrics on individually normalized lead signals at 100 Hz."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import pandas as pd
import torch
from .data100 import read_signal,verify
from src.transforms import apply_strategy
from src.metrics import _single_lead_metrics,LEAD_ORDER,METRIC_KEYS
from .train import build,EPOCHS
from ecg_comparison.splits import sha256

def report(records,y,p,out):
    if not np.isfinite(p).all() or y.shape!=p.shape:raise ValueError('Invalid predictions')
    rows=[]
    for i,r in enumerate(records.itertuples()):
        for j,lead in enumerate(LEAD_ORDER):
            rows.append(dict(ecg_id=r.ecg_id,patient_id=r.patient_id,lead=lead,
                **_single_lead_metrics(y[i,:,j],p[i,:,j])))
        if (i+1)%500==0:print(f'Metrics {i+1}/{len(records)}',flush=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(out/'per_record_lead_metrics.csv',index=False)
    leads=frame.groupby('lead',sort=False)[METRIC_KEYS].mean()
    leads.to_csv(out/'per_lead_summary.csv')
    groups={'mInd':['V1','V3','V4','V5','V6'],
            'mOther':[k for k in LEAD_ORDER if k not in ('I','II','V2')],'mAll':LEAD_ORDER}
    table=pd.DataFrame({k:leads.loc[v].mean() for k,v in groups.items()}).T
    table.to_csv(out/'summary.csv')
    print(table.to_string())

def main(cfg):
    out=Path(cfg['out'])
    history=json.loads((out/'history.json').read_text())
    assert history[-1]['epoch']==EPOCHS
    root=Path(cfg['data'])
    parts,digest=verify(root,Path(cfg['splits']))
    assert digest==cfg['manifest']
    records=parts['test']
    weights=out/('fold1.pth' if cfg['mode']=='ORIGINAL' else 'best.pth')
    epoch=EPOCHS if cfg['mode']=='ORIGINAL' else max(history,key=lambda r:r['val_pcc'])['epoch']
    model=build()
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
    model.cuda().eval()
    # Original loader normalizes each lead separately. Only I, II, V2 enter forward.
    y=np.stack([read_signal(root,r) for r in records.itertuples()])
    x=apply_strategy(y,'EGV2')
    np.testing.assert_array_equal(x,y[:,:,[0,1,7]])
    with torch.inference_mode():
        p=torch.cat([model(b.cuda()).float().cpu() for b in torch.from_numpy(x).split(32)]).numpy()
    dst=out/'test_100Hz';dst.mkdir(exist_ok=True)
    records.to_csv(dst/'test_records.csv',index=False)
    np.savez_compressed(dst/'predictions.npz',ecg_id=records.ecg_id.to_numpy(),prediction_z=p,fs=100)
    report(records,y,p,dst)
    (dst/'evaluation.json').write_text(json.dumps(dict(weights=weights.name,epoch=epoch,
        weight_sha256=sha256(weights),fold=1,manifest=digest,protocol=cfg['mode'],fs=100,
        scale='per-record per-lead z-score, not mV',patients=int(records.patient_id.nunique()),
        ecgs=len(records)),indent=2))
if __name__=='__main__':main(json.loads(Path(sys.argv[1]).read_text()))
