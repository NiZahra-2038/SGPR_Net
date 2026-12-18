"""Native-resolution evaluation and equal-dataset aggregation."""
import math
import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity
from .model import lum, dx, dy

def metrics(p,y):
    a=p[0].permute(1,2,0).cpu().numpy(); b=y[0].permute(1,2,0).cpu().numpy(); mse=float(np.mean((a-b)**2))
    pl=lum(p); yl=lum(y); gx=dx(pl); gy=dy(pl); tx=dx(yl); ty=dy(yl); fx=tx.abs()<.01; fy=ty.abs()<.01
    h=np.bincount((a*255).round().astype(np.uint8).ravel(),minlength=256); q=h[h>0]/h.sum()
    return dict(psnr=-10*math.log10(max(mse,1e-12)),ssim=structural_similarity(b,a,data_range=1,channel_axis=-1),mse=mse,ambe=float(abs(pl.mean()-yl.mean())),entropy=float(-(q*np.log2(q)).sum()),gradient_mae=float((gx-tx).abs().mean()+(gy-ty).abs().mean()),flat_gradient=float(((gx.abs()*fx).sum()+(gy.abs()*fy).sum())/(fx.sum()+fy.sum()).clamp_min(1)))

METRICS=['psnr','ssim','mse','ambe','entropy','gradient_mae','flat_gradient']
KEYS=['id','dataset','group','image']
def read(p):
    with Image.open(p) as im: a=np.array(im.convert('RGB'),dtype=np.float32)/255.
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2,0,1)))[None]
def summarize(df):
    g=df.groupby(['dataset','group'])[METRICS].mean().groupby('dataset').mean(); g.loc['MACRO']=g.mean(); return g
