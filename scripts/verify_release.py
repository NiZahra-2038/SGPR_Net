"""Validate the archived data identities without GPU, images or checkpoints."""
from pathlib import Path
import hashlib
from zipfile import ZipFile
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
data=ROOT/'data'
assert hashlib.sha256((data/'audited_manifests.zip').read_bytes()).hexdigest()=='8c9c78f100084ce3c130d2dfa885770a691d1d61c9e2c7acf6fe27a80a592ad1'
assert hashlib.sha256((data/'image_index.csv').read_bytes()).hexdigest()=='076877e6188eb9a5d6737ca187fed27d1e2a6c885e4a9fbd16619f526b5b2857'
assert hashlib.sha256((data/'historical/per_image.csv').read_bytes()).hexdigest()=='96b5f9973d78693198d9aeea35f276e1ce4bc5dc1afde795793030ef403f88b1'
with ZipFile(data/'audited_manifests.zip') as z:
    a,b,c=[pd.read_csv(z.open(f),dtype={'image':str,'group':str}) for f in ('train_manifest.csv','validation_manifest.csv','reserved_evaluation_manifest.csv')]
assert (len(a),len(b),len(c))==(6868,166,265)
for x,y in ((a,b),(a,c),(b,c)):
    assert not set(zip(x.dataset,x.group))&set(zip(y.dataset,y.group))
    assert not (set(x.lh)|set(x.hh))&(set(y.lh)|set(y.hh))
idx=pd.read_csv(data/'image_index.csv',dtype={'id':str,'group':str,'image':str},keep_default_na=False)
for name,d in [('validation',b),('reserved',c)]:
    q=idx[idx.split.eq(name)]
    assert q.id.is_unique and len(q)==len(d)
    assert set(zip(q.dataset,q.group,q.low,q.high))==set(zip(d.dataset,d.group,d.low,d.high))
old=pd.read_csv(data/'historical/per_image.csv',dtype={'id':str,'group':str,'image':str})
for name,g in old.groupby('model'):
    assert len(g)==265 and g.id.is_unique
    keys=['id','dataset','group','image']
    assert set(map(tuple,g[keys].to_numpy()))==set(map(tuple,idx[idx.split.eq('reserved')][keys].to_numpy()))
print('Verified exact split/index/score bytes, no group or decoded-image hash overlap, and historical row identities.')
