from pathlib import Path
import hashlib,json,zipfile
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent
SEEDS=[42,123,3407]
METRICS=['psnr','ssim','mse','ambe','entropy','gradient_mae','flat_gradient']
KEYS=['id','dataset','group','image']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:pd.read_csv(p,dtype={'id':str,'group':str,'image':str})
manifest=BASE.parent.parent/'audited_manifests.zip'
with zipfile.ZipFile(manifest) as z:
    ref=pd.read_csv(z.open('reserved_evaluation_manifest.csv'),dtype={'group':str,'image':str})
assert len(ref)==265
refkeys=set(map(tuple,ref[['dataset','group','image']].to_numpy()))
orig=read(BASE.parent/'perimage.csv')
for study,arms,method,reference_arm in [
 ('target_centering',['backbone','sgpr_original','uncentered_output_centered_target','uncentered_output_mean_restored_target'],'SGPR-Net','sgpr_original'),
 ('cross_backbone',['backbone','fourllie_zero_shot','fourllie_refit'],'FourLLIE','backbone')]:
    d=BASE/study; parts=[]
    for seed in SEEDS:
        run=d/f'seed_{seed}'; m=json.loads((run/'evaluation_complete.json').read_text()); c=json.loads((run/'training_complete.json').read_text())['config']
        assert m['sha']==sha(run/'reserved_per_image.csv') and m['training_complete_sha']==sha(run/'training_complete.json')
        assert c['manifest']==sha(manifest) and c['seed']==seed and c['study']==study
        p=read(run/'reserved_per_image.csv');assert len(p)==265*len(arms) and not p.duplicated(['arm','id']).any()
        assert set(p.arm)==set(arms) and set(p.seed)=={seed} and np.isfinite(p[METRICS]).all().all()
        for a,g in p.groupby('arm'): assert set(map(tuple,g[['dataset','group','image']].to_numpy()))==refkeys
        parts.append(p)
    raw=pd.concat(parts,ignore_index=True)
    archived=read(d/'per_image_all_completed.csv')
    pd.testing.assert_frame_equal(raw,archived,check_exact=False,rtol=1e-10,atol=1e-12)
    ref1=raw[raw.arm==reference_arm].set_index(['seed',*KEYS]).sort_index()
    ref2=orig[orig.method==method].set_index(['seed',*KEYS]).sort_index()
    assert ref1.index.equals(ref2.index)
    assert np.max(abs(ref1.psnr-ref2.psnr))<1e-5
    detail=raw.groupby(['seed','arm','dataset','group'])[METRICS].mean().groupby(level=[0,1,2]).mean().reset_index()
    macro=detail.groupby(['seed','arm'])[METRICS].mean().reset_index().assign(dataset='MACRO')
    detail=pd.concat([detail,macro],ignore_index=True)
    pd.testing.assert_frame_equal(detail.set_index(['seed','arm','dataset']).sort_index(),read(d/'per_seed_dataset.csv').set_index(['seed','arm','dataset']).sort_index(),check_exact=False,atol=1e-10,rtol=1e-9)
    summary=detail.groupby(['arm','dataset'])[METRICS].agg(['mean','std']);summary.columns=['_'.join(c) for c in summary.columns]
    reported=read(d/'mean_sd.csv').set_index(['arm','dataset']).drop(columns='n_seeds')
    pd.testing.assert_frame_equal(summary.sort_index(),reported.sort_index(),check_exact=False,atol=1e-10,rtol=1e-9)
    rng=np.random.default_rng(42); B=10000; draw=rng.integers(0,3,(B,3))
    z=raw.pivot(index=['seed','dataset','group','id'],columns='arm',values='psnr')
    ds_draw={k:rng.integers(0,g.index.get_level_values('group').nunique(),(B,g.index.get_level_values('group').nunique())) for k,g in z.groupby('dataset')}
    for c in read(d/'paired_bootstrap_psnr.csv').itertuples():
        a,b=c.contrast.split('_minus_'); scene=(z[a]-z[b]).groupby(['seed','dataset','group']).mean().unstack('seed').sort_index()
        vals=[]; means=[]
        for ds,w in scene.groupby('dataset'):
            v=w[SEEDS].to_numpy().T; vals.append(v[draw[:,:,None],ds_draw[ds][:,None,:]].mean((1,2)));means.append(v.mean())
        lo,hi=np.quantile(np.mean(vals,axis=0),[.025,.975])
        assert np.allclose([np.mean(means),lo,hi],[c.mean,c.lo95,c.hi95],atol=1e-10,rtol=1e-9)
    print(study, len(raw),'rows; manifest, replay, hashes, macro summaries and bootstrap verified')
for p in (BASE/'profiling').glob('*.json'):
    meta=json.loads(p.read_text()); csv=p.with_suffix('.csv'); assert sha(csv)==meta['sha'] and meta['config']['manifest']==sha(manifest)
    d=read(csv); assert len(d)==9 and (d.conv_linear_FLOPs_2_per_MAC==2*d.conv_linear_MACs).all()
    print('profiling:',len(d),'rows; hash and counted-operation arithmetic verified')
