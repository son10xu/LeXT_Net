from pathlib import Path
import json,os
import numpy as np
import pandas as pd
import wfdb
from src.datasets import LEAD_ORDER,_ensure_10s,_zscore_normalize,_resample_to_target
from ecg_comparison.splits import load_manifest,sha256

def verify(root,splits):
    frames,digest=load_manifest(splits)
    meta=root/'ptbxl_database.csv'
    summary=json.loads((splits/'split_summary.json').read_text())
    assert sha256(meta)==summary['metadata_sha256']
    base=pd.read_csv(meta,index_col='ecg_id').sort_index()
    parts={k:frames[f'fold1/{k}.csv'] for k in ('train','inner_train','val','test')}
    assert [len(v) for v in parts.values()]==[17646,15876,1770,4153]
    assert len(base)==21799 and base.patient_id.nunique()==18869
    for f in parts.values():
        rows=base.loc[f.ecg_id]
        assert np.array_equal(rows.patient_id.to_numpy(),f.patient_id.to_numpy())
        assert rows.filename_lr.tolist()==f.filename_lr.tolist()
    return parts,digest

def read_signal(root,row):
    path=(root/row.filename_lr).resolve()
    assert path.is_relative_to(root.resolve())
    x,h=wfdb.rdsamp(str(path))
    assert [s.upper() for s in h['sig_name'][:12]]==[s.upper() for s in LEAD_ORDER]
    x=_resample_to_target(x[:,:12].astype(np.float32),h['fs'])
    x=_ensure_10s(x,str(row.ecg_id))
    if x is None or not np.isfinite(x).all(): raise ValueError(row.ecg_id)
    return _zscore_normalize(x)

def prepare(root,records,path):
    # Run once before torchrun. Cache only the chosen training and validation sets.
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp.npy')
    a=np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=(len(records),1000,12))
    for i,row in enumerate(records.itertuples()):
        a[i]=read_signal(root,row)
        if (i+1)%2000==0:print(path.name,i+1,len(records),flush=True)
    a.flush()
    del a
    os.replace(tmp,path)
