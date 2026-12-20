"""Verify exact checkpoint/score provenance and regenerate the seven-method paper table."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 123, 3407)
METRICS = ['psnr', 'ssim', 'mse', 'ambe', 'entropy', 'gradient_mae', 'flat_gradient']
KEYS = ['id', 'dataset', 'group', 'image']
SOURCE = 'e569901585a0e445f3be5a0562b2a41562099b77'
MANIFEST = '8c9c78f100084ce3c130d2dfa885770a691d1d61c9e2c7acf6fe27a80a592ad1'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return pd.read_csv(p, dtype={k: str for k in KEYS})

def summarize(rows):
    g = rows.groupby(['dataset', 'group'])[METRICS].mean().groupby('dataset').mean()
    g.loc['MACRO'] = g.mean()
    return g.reset_index()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, help='Optional regenerated comparison CSV')
    args = p.parse_args()
    data = ROOT/'data/comparators/fourllie'
    assert sha(ROOT/'data/audited_manifests.zip') == MANIFEST
    idx = read(ROOT/'data/image_index.csv').query("split == 'reserved'")
    assert len(idx) == 265 and idx.id.is_unique
    archived = read(data/'perimage.csv')
    assert len(archived) == 1590 and not archived.duplicated(['method','seed','id']).any()
    assert set(archived.method) == {'SGPR-Net', 'FourLLIE'}
    for seed in SEEDS:
        cd = ROOT/'checkpoints/fourllie'/f'seed_{seed}'
        dd = data/f'seed_{seed}'
        complete = json.loads((cd/'complete.json').read_text())
        prov = json.loads((cd/'prediction_provenance.json').read_text())
        cfg = complete['config']
        assert cfg['seed'] == seed and cfg['method'] == 'FourLLIE'
        assert cfg['epochs'] == 60 and cfg['steps'] == 160 and cfg['batch'] == 8
        assert cfg['manifest'] == prov['manifest'] == MANIFEST
        assert cfg['commit'] == prov['official_commit'] == SOURCE
        assert cfg == prov['training_config'] and prov['training_updates'] == 9600
        assert prov['checkpoint_selection'] == 'validation_macro_psnr'
        assert sha(cd/'best.pt') == complete['best_sha256'] == prov['checkpoint_sha256']
        assert sha(dd/'reserved_summary.csv') == prov['summary_sha256']
        assert sha(dd/'reserved_per_image.csv') == prov['per_image_sha256']
        hist = pd.read_csv(dd/'history.csv')
        assert len(hist) == 60 and list(hist.epoch) == list(range(1,61))
        assert int(hist.loc[hist.val_macro_psnr.idxmax(),'epoch']) == complete['best_epoch']
        assert np.isclose(hist.val_macro_psnr.max(),complete['best_val_macro_psnr'])
        original = read(dd/'reserved_per_image.csv').drop(columns='id')
        raw = original.merge(idx[KEYS], on=['dataset','group','image'], validate='one_to_one')
        assert len(raw) == 265
        matching = archived[(archived.method == 'FourLLIE') & (archived.seed == seed)]
        a = raw.set_index(KEYS).sort_index()[METRICS]
        b = matching.set_index(KEYS).sort_index()[METRICS]
        assert a.index.equals(b.index) and np.allclose(a,b,rtol=1e-10,atol=1e-12)
        print(f'Seed {seed}: selected epoch {complete["best_epoch"]}; checkpoint and all 265 reserved scores verified.')
    parts = []
    for (method, seed), rows in archived.groupby(['method','seed']):
        assert len(rows) == 265
        assert set(map(tuple,rows[KEYS].values)) == set(map(tuple,idx[KEYS].values))
        parts.append(summarize(rows).assign(method=method,seed=seed))
    seeds = pd.concat(parts,ignore_index=True)
    expected = pd.read_csv(data/'seed.csv')
    a = seeds.set_index(['method','seed','dataset']).sort_index()[METRICS]
    b = expected.set_index(['method','seed','dataset']).sort_index()[METRICS]
    assert a.index.equals(b.index) and np.allclose(a,b,rtol=1e-10,atol=1e-12)
    three = seeds.groupby(['method','dataset'])[METRICS].agg(['mean','std'])
    three.columns = ['_'.join(x) for x in three.columns]
    prev = pd.read_csv(data/'mean.csv').set_index(['method','dataset']).sort_index()
    assert three.index.equals(prev.index) and np.allclose(three,prev[three.columns],rtol=1e-10,atol=1e-12)
    fixed = read(ROOT/'data/historical/per_image.csv')
    assert set(fixed.model) == {'SNR-Aware','Retinexformer','MambaLLIE','Multinex','HVI-CIDNet'}
    combined = [three.reset_index().assign(n_training_seeds=3,protocol='three independent training seeds')]
    for method, rows in fixed.groupby('model'):
        assert len(rows)==265 and set(map(tuple,rows[KEYS].values))==set(map(tuple,idx[KEYS].values))
        z = summarize(rows).rename(columns={m:m+'_mean' for m in METRICS})
        for m in METRICS: z[m+'_std'] = np.nan
        combined.append(z.assign(method=method,n_training_seeds=np.nan,protocol='historical fixed checkpoint'))
    combined = pd.concat(combined,ignore_index=True)
    if args.output: combined.to_csv(args.output,index=False)
    print(combined[combined.dataset.eq('MACRO')][['method','psnr_mean','ssim_mean','protocol']].sort_values('psnr_mean',ascending=False).to_string(index=False))

if __name__ == '__main__':
    main()
