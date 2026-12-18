"""Restore one RGB image with a trusted SGPR-Net backbone/refinement checkpoint pair."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .model import ContextSGPR, AGRIR
from .metrics import read

def load_models(backbone_path, refiner_path, device):
    backbone=ContextSGPR().to(device).eval().requires_grad_(False)
    refiner=AGRIR("B_regional").to(device).eval().requires_grad_(False)
    # Checkpoints must be authored by the researcher or independently trusted.
    for model, path in [(backbone,backbone_path),(refiner,refiner_path)]:
        state=torch.load(path,map_location="cpu",weights_only=True)
        model.load_state_dict(state["model"] if "model" in state else state,strict=True)
    return backbone,refiner

@torch.inference_mode()
def enhance(x, backbone, refiner):
    p=backbone(x)[0].clamp(0,1)
    return refiner.apply(x,p)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--backbone",type=Path,required=True)
    p.add_argument("--refiner",type=Path,required=True)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=p.parse_args()
    net,head=load_models(args.backbone,args.refiner,args.device)
    x=read(args.input).to(args.device)
    y=enhance(x,net,head)
    assert y.shape==x.shape and torch.isfinite(y).all()
    img=(y[0].permute(1,2,0).cpu().numpy()*255).clip(0,255).round().astype(np.uint8)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(img).save(args.output)
if __name__=="__main__":
    main()
