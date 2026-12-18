"""Final inference architecture; preserves original checkpoint keys and computation."""
import torch
from torch import nn
import torch.nn.functional as F
CONTEXT=128
GRID=16
LIMIT=.35

def lum(x): return (x*x.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
def dx(x): return x[:,:,:,1:]-x[:,:,:,:-1]
def dy(x): return x[:,:,1:,:]-x[:,:,:-1,:]
def up(x,size): return F.interpolate(x,size=size,mode='bilinear',align_corners=False)
def pool(x,k): return F.avg_pool2d(x,k,k)
def structural_features(x):
    l=lum(x); out=[x,l]
    for k in (1,2,4):
        s=l if k==1 else F.avg_pool2d(F.pad(l,(k,k,k,k),mode='replicate'),2*k+1,1)
        out += [F.pad(dx(s),(0,1,0,0)),F.pad(dy(s),(0,0,0,1))]
    return torch.cat(out,1)
class Block(nn.Module):
    def __init__(self,c):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.GELU(),nn.Conv2d(c,c,3,padding=1))
    def forward(self,x): return x+self.net(x)
def make_stage(a,b,n=2): return nn.Sequential(nn.Conv2d(a,b,3,padding=1),*[Block(b) for _ in range(n)])
class SGPR(nn.Module):
    def __init__(self,variant='sgpr'):
        super().__init__(); self.variant=variant
        self.e0=make_stage(10,32); self.e1=make_stage(32,64); self.e2=make_stage(64,96,3)
        self.q=nn.Sequential(nn.Conv2d(96,32,3,padding=1),nn.GELU(),nn.Conv2d(32,1,1))
        self.c=nn.Conv2d(96,3,3,padding=1)
        self.d1=make_stage(96+64+1,64); self.r1=nn.Conv2d(64,3,3,padding=1)
        self.d0=make_stage(64+32+1,32); self.r0=nn.Conv2d(32,3,3,padding=1)
        for m in (self.r1,self.r0): nn.init.normal_(m.weight,std=.001); nn.init.zeros_(m.bias)
    def forward(self,x):
        h,w=x.shape[-2:]; x=F.pad(x,(0,(-w)%32,0,(-h)%32),mode='replicate')
        a=self.e0(structural_features(x)); b=self.e1(pool(a,2)); c=self.e2(pool(b,2))
        q=self.q(pool(c,8)); g=torch.sigmoid(q) if self.variant=='sgpr' else torch.zeros_like(q)
        p2=torch.sigmoid(self.c(c)); d=self.d1(torch.cat([up(c,b.shape[-2:]),b,up(g,b.shape[-2:])],1)); p1=up(p2,b.shape[-2:])+self.r1(d)
        e=self.d0(torch.cat([up(d,a.shape[-2:]),a,up(g,a.shape[-2:])],1)); p0=up(p1,a.shape[-2:])+self.r0(e)
        return p0[:,:,:h,:w],p1,p2,q


class ContextSGPR(SGPR):
    def __init__(self,mode='context'):
        super().__init__('sgpr'); self.mode=mode
        self.scene=nn.Sequential(nn.AvgPool2d(4),make_stage(3,32,2),nn.Conv2d(32,48,3,padding=1),nn.GELU())
        self.fuse=nn.Sequential(nn.Conv2d(96+48+48,96,1),nn.GELU(),nn.Conv2d(96,96,1))
        nn.init.zeros_(self.fuse[-1].weight); nn.init.zeros_(self.fuse[-1].bias)
        for layer in (self.e0,self.e1,self.e2,self.q): layer.requires_grad_(False)
        if mode=='control': self.scene.requires_grad_(False); self.fuse.requires_grad_(False)
    def forward(self,x,thumb=None,box=None):
        h,w=x.shape[-2:]; n=x.shape[0]
        if thumb is None:
            thumb=F.interpolate(x,size=(CONTEXT,CONTEXT),mode='area')
            box=x.new_tensor([0,0,h,w]).expand(n,4)
        x=F.pad(x,(0,(-w)%32,0,(-h)%32),mode='replicate')
        a=self.e0(structural_features(x)); b=self.e1(pool(a,2)); c=self.e2(pool(b,2))
        q=self.q(pool(c,8)); g=q.sigmoid()
        if self.mode=='context':
            s=self.scene(thumb); ch,cw=c.shape[-2:]
            # Pixel-center coordinates in the original scene; align_corners=False.
            box=box.float(); yy=(torch.arange(ch,device=x.device,dtype=torch.float32)+.5)*4
            xx=(torch.arange(cw,device=x.device,dtype=torch.float32)+.5)*4
            gy=2*(box[:,0,None]+yy[None,:])/box[:,2,None]-1
            gx=2*(box[:,1,None]+xx[None,:])/box[:,3,None]-1
            grid=torch.stack([gx[:,None,:].expand(n,ch,cw),gy[:,:,None].expand(n,ch,cw)],-1)
            local=F.grid_sample(s.float(),grid,mode='bilinear',padding_mode='border',align_corners=False).to(c.dtype)
            global_context=s.mean((2,3),keepdim=True).expand(-1,-1,ch,cw)
            c=c+self.fuse(torch.cat([c,local,global_context],1))
        p2=torch.sigmoid(self.c(c)); d=self.d1(torch.cat([up(c,b.shape[-2:]),b,up(g,b.shape[-2:])],1)); p1=up(p2,b.shape[-2:])+self.r1(d)
        e=self.d0(torch.cat([up(d,a.shape[-2:]),a,up(g,a.shape[-2:])],1)); p0=up(p1,a.shape[-2:])+self.r0(e)
        return p0[:,:,:h,:w],p1,p2,q


def features(x,p): return F.interpolate(torch.cat([x,p],1),size=(128,128),mode='area')
@torch.no_grad()
def targets(p,y):
    e=(y-p).mean(1,keepdim=True); g=e.mean((2,3),keepdim=True)
    r=F.adaptive_avg_pool2d(e-g,(GRID,GRID)); r=r-r.mean((2,3),keepdim=True)
    return g,r

class AGRIR(nn.Module):
    def __init__(self,arm):
        super().__init__(); self.arm=arm
        self.encoder=nn.Sequential(nn.Conv2d(6,24,5,stride=2,padding=2),nn.GELU(),nn.Conv2d(24,32,3,stride=2,padding=1),nn.GELU(),nn.Conv2d(32,48,3,stride=2,padding=1),nn.GELU(),nn.Conv2d(48,48,3,padding=1),nn.GELU())
        self.global_head=nn.Sequential(nn.Linear(96,48),nn.GELU(),nn.Linear(48,1))
        self.region_head=nn.Sequential(nn.Conv2d(96,32,3,padding=1),nn.GELU(),nn.Conv2d(32,1,1))
        for layer in [self.global_head[-1],self.region_head[-1]]: nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
    def forward(self,f):
        z=self.encoder(f); avg=z.mean((2,3)); mx=z.amax((2,3)); ctx=torch.cat([avg,mx],1)
        g=LIMIT*self.global_head(ctx).tanh()[:,:,None,None]
        r=self.region_head(torch.cat([z,avg[:,:,None,None].expand_as(z)],1)).tanh()
        r=LIMIT/2*(r-r.mean((2,3),keepdim=True))
        if self.arm=='A_global': r=r*0
        if self.arm=='B_regional': g=g*0
        return g,r
    def apply(self,x,p):
        g,r=self(features(x,p)); r=F.interpolate(r,size=p.shape[-2:],mode='bilinear',align_corners=False); r=r-r.mean((2,3),keepdim=True)
        return (p+g+r).clamp(0,1)

