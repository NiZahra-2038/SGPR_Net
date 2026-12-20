import numpy as np,pandas as pd
from pathlib import Path
p=Path(__file__).resolve().parent
read=lambda n:pd.read_csv(p/(n+'.csv'),dtype={'group':str,'image':str})
r=read('per_image_all_completed');m=['psnr','ssim','mse','ambe','entropy','gradient_mae','flat_gradient'];k=['seed','arm','dataset'];keys=['seed','id','dataset','group','image']
assert r.shape==(5565,17) and not r.duplicated(['seed','arm','id']).any() and np.isfinite(r.select_dtypes('number')).all().all()
assert (r.groupby(['seed','arm']).size()==265).all()
g=r.groupby(k+['group'])[m].mean().groupby(level=[0,1,2]).mean()
macro=g.groupby(level=[0,1]).mean().assign(dataset='MACRO').set_index('dataset',append=True)
agg=pd.concat([g,macro]).sort_index()
assert np.allclose(agg,read('per_seed_dataset').set_index(k).sort_index()[m],rtol=1e-12,atol=1e-12)
s=agg.groupby(['arm','dataset'])[m].agg(['mean','std']);s.columns=['_'.join(x) for x in s.columns];assert np.allclose(s,read('mean_sd').set_index(['arm','dataset']).sort_index()[s.columns],atol=1e-12)
diag=['correction_abs','correction_max','correction_mean','clipping_fraction']
dg=r.groupby(k+['group'])[diag].mean().groupby(level=[0,1,2]).mean()
assert np.allclose(dg,read('correction_diagnostics').set_index(k).sort_index()[diag],atol=1e-12)
reference='grid16_alpha035';arms=['grid4_alpha035','grid8_alpha035','grid16_alpha0175','grid16_alpha070']
mps=agg.psnr.unstack('arm');contrasts=pd.DataFrame({a+'_minus_ref':mps[a]-mps[reference] for a in arms});contrasts['reference_gain']=mps[reference]-mps.backbone
assert np.allclose(contrasts,read('paired_sensitivity_psnr').set_index(['seed','dataset']).sort_index()[contrasts.columns],atol=1e-12)
prov=read('reference_provenance');assert list(prov.seed)==[42,123,3407] and (prov.reference_source=='reused_factorial').all() and (prov.hardware==prov.control_hardware).all()
# compare actual full prior factorial image-level anchors, wherever installed.
prior=p.parent/'regional_factorial'/'per_image_all_completed.csv'
if not prior.exists(): prior=Path('upload/per_image_all_completed.csv')
old=pd.read_csv(prior,dtype={'group':str,'image':str})
for a,b in [('backbone','backbone'),('original_regional','original_regional'),(reference,'bounded_centered')]:
 x=r[r.arm==a].set_index(keys).sort_index()[m];y=old[old.arm==b].set_index(keys).sort_index()[m];assert x.index.equals(y.index)
 print(a,'prior max abs metric diff',abs(x-y).max().to_dict());assert np.allclose(x,y,atol=1e-5)
print('All seven CSVs cross-checked, reference replay and provenance verified.')
print('DATASET PSNR\n',g.psnr.groupby(['arm','dataset']).mean().unstack('arm').round(6).to_string())
print('MACRO DIAGNOSTICS\n',dg.groupby('arm').mean().to_string())
print('MAX OBSERVED\n',r.groupby('arm')[['correction_max','correction_mean','clipping_fraction']].agg(['min','max']).to_string())
q=r.pivot(index=['seed','dataset','group','id'],columns='arm',values=['psnr','ssim'])
for a in arms+[reference]:
 d=q.xs(a,axis=1,level=1)-q.xs('backbone',axis=1,level=1)
 print(a,'gain over bypass',(d>0).sum().to_dict())
print('DATASET CONTRASTS\n',contrasts.groupby('dataset').mean().round(6).to_string())
rng=np.random.default_rng(42);B=10000;seed_draw=rng.integers(0,3,(B,3));z=q.psnr
ds_draw={}
for dataset,j in z.groupby('dataset'):
 n=j.index.get_level_values('group').nunique();ds_draw[dataset]=rng.integers(0,n,(B,n))
comps={a:z[a]-z[reference] for a in arms};comps['reference_gain']=z[reference]-z.backbone
boot=[]
for a,d in comps.items():
 scene=d.groupby(['seed','dataset','group']).mean().unstack('seed').sort_index()
 vals=[];means=[]
 for dataset,w in scene.groupby('dataset'):
  v=w[[42,123,3407]].to_numpy().T;vals.append(v[seed_draw[:,:,None],ds_draw[dataset][:,None,:]].mean((1,2)));means.append(v.mean())
 lo,hi=np.quantile(np.mean(vals,axis=0),[.025,.975]);boot.append(dict(contrast=a,mean=np.mean(means),lo95=lo,hi95=hi,draws=B))
boot=pd.DataFrame(boot);b=read('paired_bootstrap_psnr');assert (boot.contrast==b.contrast).all() and np.allclose(boot.iloc[:,1:],b.iloc[:,1:],atol=1e-12)
print('BOOTSTRAP REPRODUCED\n',boot.to_string(index=False))
