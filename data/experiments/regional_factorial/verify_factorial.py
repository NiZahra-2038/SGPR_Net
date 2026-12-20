import pandas as pd,numpy as np
from pathlib import Path
p=Path(__file__).resolve().parent
read=lambda n:pd.read_csv(p/(n+'.csv'),dtype={'group':str,'image':str})
r=read('per_image_all_completed');m=['psnr','ssim','mse','ambe','entropy','gradient_mae','flat_gradient'];k=['seed','arm','dataset']
assert r.shape==(4770,17) and not r.duplicated(['seed','arm','id']).any() and np.isfinite(r.select_dtypes('number')).all().all()
assert (r.groupby(['seed','arm']).size()==265).all()
old=pd.read_csv(p.parent/'ablation_archive.csv',dtype={'group':str,'image':str})
keys=['seed','id','dataset','group','image']
for a,b in [('original_regional','full'),('backbone','no_refinement')]:
 x=r[r.arm==a].set_index(keys).sort_index()[m];y=old[old.arm==b].set_index(keys).sort_index()[m];assert x.index.equals(y.index)
 print(a,'old archive max abs score diff',abs(x-y).max().to_dict())
g=r.groupby(k+['group'])[m].mean().groupby(level=[0,1,2]).mean()
macro=g.groupby(level=[0,1]).mean().assign(dataset='MACRO').set_index('dataset',append=True)
agg=pd.concat([g,macro]).sort_index()
assert np.allclose(agg,read('per_seed_dataset').set_index(k).sort_index()[m],rtol=1e-12,atol=1e-12)
s=agg.groupby(['arm','dataset'])[m].agg(['mean','std']);s.columns=['_'.join(x) for x in s.columns];assert np.allclose(s,read('mean_sd').set_index(['arm','dataset']).sort_index()[s.columns],atol=1e-12)
diag=['correction_abs','correction_max','correction_mean','clipping_fraction']
dg=r.groupby(k+['group'])[diag].mean().groupby(level=[0,1,2]).mean()
assert np.allclose(dg,read('correction_diagnostics').set_index(k).sort_index()[diag],atol=1e-12)
mps=agg.psnr.unstack('arm')
contrasts=pd.DataFrame({'bound_effect_centered':mps.bounded_centered-mps.linear_centered,'bound_effect_uncentered':mps.bounded_uncentered-mps.linear_uncentered,'center_effect_bounded':mps.bounded_centered-mps.bounded_uncentered,'center_effect_linear':mps.linear_centered-mps.linear_uncentered,'interaction':mps.bounded_centered-mps.bounded_uncentered-mps.linear_centered+mps.linear_uncentered,'regional_gain':mps.bounded_centered-mps.backbone,'original_vs_retrained':mps.original_regional-mps.bounded_centered})
assert np.allclose(contrasts,read('paired_factorial_psnr').set_index(['seed','dataset']).sort_index()[contrasts.columns],atol=1e-12)
print('All five CSVs agree.');print('DATASET PSNR means');print(g.psnr.groupby(['arm','dataset']).mean().unstack('arm').round(6).to_string())
print('MACRO DIAGNOSTICS');print(dg.groupby('arm').mean().to_string())
print('MAX OBSERVED');print(r.groupby('arm')[['correction_max','correction_mean','clipping_fraction']].agg(['min','max']).to_string())
q=r.pivot(index=['seed','dataset','group','id'],columns='arm',values=['psnr','ssim'])
print('IMAGE gain counts')
for a in ['original_regional','bounded_centered','bounded_uncentered','linear_centered','linear_uncentered']:
 for b in ['backbone']+(['bounded_centered'] if a not in ['bounded_centered','original_regional'] else []):
  diff=q.xs(a,axis=1,level=1)-q.xs(b,axis=1,level=1)
  print(a,b,(diff>0).sum().to_dict(), 'of',len(diff))
print('FACTORIAL DATASET CONTRASTS');print(contrasts.groupby('dataset').mean().round(6).to_string())
print('BOOTSTRAPS')
rng=np.random.default_rng(42);B=10000;seeds=rng.integers(0,3,(B,3))
ps=q.psnr
comparisons={'bound_centered':ps.bounded_centered-ps.linear_centered,'bound_uncentered':ps.bounded_uncentered-ps.linear_uncentered,
'center_bounded':ps.bounded_centered-ps.bounded_uncentered,'center_linear':ps.linear_centered-ps.linear_uncentered,
'interaction':ps.bounded_centered-ps.bounded_uncentered-ps.linear_centered+ps.linear_uncentered,'regional_gain':ps.bounded_centered-ps.backbone,'original_vs_retrained':ps.original_regional-ps.bounded_centered}
for a,d in comparisons.items():
 z=d.groupby(['seed','dataset','group']).mean().unstack('seed'); vals=[]
 for _,w in z.groupby('dataset'):
  v=w.to_numpy().T;n=v.shape[1];scenes=rng.integers(0,n,(B,n));vals.append(v[seeds[:,:,None],scenes[:,None,:]].mean((1,2)))
 print(a,np.mean([w.to_numpy().mean() for _,w in z.groupby('dataset')]),np.quantile(np.mean(vals,axis=0),[.025,.975]))
