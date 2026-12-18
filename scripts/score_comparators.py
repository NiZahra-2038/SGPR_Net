"""Rescore separately obtained official comparator prediction arrays against the audited reserved set."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sgpr.metrics import metrics, read

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index",type=Path,default=Path(__file__).resolve().parents[1]/"data/image_index.csv")
    parser.add_argument("--prediction-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--models",nargs="+",default=["SNR-Aware","Retinexformer","MambaLLIE","HVI-CIDNet","Multinex"])
    args=parser.parse_args()
    idx=pd.read_csv(args.index,dtype={"id":str,"image":str,"group":str},keep_default_na=False)
    idx=idx[idx.split.eq("reserved")]
    assert len(idx)==265 and idx.id.is_unique
    rows=[]
    with torch.inference_mode():
        for model in args.models:
            for r in idx.itertuples(index=False):
                a=np.load(args.prediction_root/model/(r.id+".npy"),allow_pickle=False)
                assert a.dtype==np.float32 and a.ndim==3 and a.shape[-1]==3 and np.isfinite(a).all() and 0<=a.min()<=a.max()<=1,(model,r.id)
                pred=torch.from_numpy(np.ascontiguousarray(a.transpose(2,0,1)))[None]
                target=read(r.high)
                assert pred.shape==target.shape,(model,r.id)
                rows.append(dict(model=model,split="reserved",id=r.id,dataset=r.dataset,group=r.group,image=r.image,**metrics(pred,target)))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output,index=False)
if __name__=="__main__":
    main()
