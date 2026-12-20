"""Recompute the three-seed, scene-paired PSNR difference and 95% percentile interval."""
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).parent
rows=pd.read_csv(root/'perimage.csv',dtype={'id':str,'group':str,'image':str})
assert len(rows)==1590 and not rows.duplicated(['method','seed','id']).any()
p=rows.pivot(index=['seed','dataset','group','image','id'],columns='method',values='psnr')
assert p.shape==(795,2) and not p.isna().any().any()
g=p.groupby(['seed','dataset','group']).mean()
d=(g['SGPR-Net']-g['FourLLIE']).unstack('seed')
assert not d.isna().any().any()
actual=d.groupby('dataset').mean().mean().mean()
rng=np.random.default_rng(42)
B=10000
seeds=rng.integers(0,3,(B,3))
vals=[]
for dataset,z in d.groupby('dataset'):
 a=z.to_numpy().T
 n=a.shape[1]
 scenes=rng.integers(0,n,(B,n))
 vals.append(a[seeds[:,:,None],scenes[:,None,:]].mean((1,2)))
bs=np.mean(vals,axis=0)
lo,hi=np.quantile(bs,[.025,.975])
print(f'Mean difference: {actual:.6f} dB; 95% percentile interval [{lo:.6f}, {hi:.6f}]')
