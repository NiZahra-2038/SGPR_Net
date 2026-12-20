"""Replay the validation-selected FourLLIE checkpoints on the audited reserved images."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sgpr.metrics import metrics, read, summarize, KEYS, METRICS

ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'e569901585a0e445f3be5a0562b2a41562099b77'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream', type=Path, required=True, help='Local FourLLIE checkout at the recorded commit')
    p.add_argument('--dataset-root', type=Path, required=True, help='Root of original Image_Datasets')
    p.add_argument('--output', type=Path, required=True, help='New output directory; does not overwrite archived scores')
    p.add_argument('--seeds', type=int, nargs='+', default=[42,123,3407], choices=[42,123,3407])
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--save-predictions', action='store_true')
    args = p.parse_args()
    upstream = args.upstream.resolve()
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=upstream,text=True).strip()==SOURCE
    assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=upstream,text=True).strip()
    sys.path.insert(0,str(upstream))
    from models.archs.FourLLIE import FourLLIE
    device = torch.device(args.device)
    idx = pd.read_csv(ROOT/'data/image_index.csv',dtype={k:str for k in KEYS},keep_default_na=False)
    idx = idx[idx.split.eq('reserved')]
    assert len(idx)==265 and idx.id.is_unique
    assert hashlib.sha256((ROOT/'data/audited_manifests.zip').read_bytes()).hexdigest()=='8c9c78f100084ce3c130d2dfa885770a691d1d61c9e2c7acf6fe27a80a592ad1'
    def path(v):
        return args.dataset_root/Path(v).relative_to('/content/drive/MyDrive/Image_Datasets')
    for seed in dict.fromkeys(args.seeds):
        ckdir = ROOT/'checkpoints/fourllie'/f'seed_{seed}'
        ck = ckdir/'best.pt'
        provenance = json.loads((ckdir/'prediction_provenance.json').read_text())
        assert hashlib.sha256(ck.read_bytes()).hexdigest()==provenance['checkpoint_sha256']
        state = torch.load(ck,map_location='cpu',weights_only=True)
        assert state['config']==provenance['training_config']
        model = FourLLIE(nf=16).to(device).eval()
        model.load_state_dict(state['model'],strict=True)
        del state
        out = args.output/f'seed_{seed}'
        out.mkdir(parents=True,exist_ok=False)
        if args.save_predictions: (out/'predictions').mkdir()
        scores = []
        with torch.no_grad():
            for row in idx.itertuples(index=False):
                x,y = read(path(row.low)),read(path(row.high))
                try:
                    pred = model(x.to(device))[0].float().cpu()
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    model.to('cpu')
                    try: pred = model(x)[0].float().cpu()
                    finally: model.to(device)
                assert pred.shape==x.shape==y.shape and torch.isfinite(pred).all()
                pred=pred.clamp(0,1)
                if args.save_predictions:
                    np.savez_compressed(out/'predictions'/f'{row.id}.npz',rgb=pred[0].permute(1,2,0).numpy())
                scores.append({**{k:getattr(row,k) for k in KEYS},**metrics(pred,y)})
        scores=pd.DataFrame(scores)
        scores.to_csv(out/'reserved_per_image.csv',index=False)
        summary=summarize(scores).reset_index()
        summary.to_csv(out/'reserved_summary.csv',index=False)
        archived=pd.read_csv(ROOT/'data/comparators/fourllie/perimage.csv',dtype={k:str for k in KEYS})
        archived=archived[(archived.method=='FourLLIE')&(archived.seed==seed)]
        a=scores.set_index(KEYS).sort_index()[METRICS]
        b=archived.set_index(KEYS).sort_index()[METRICS]
        assert a.index.equals(b.index)
        print(f'Seed {seed}: replay summary:\n{summary.to_string(index=False)}')
        print('Maximum absolute difference vs archived result by metric:',(a-b).abs().max().to_dict())
        del model

if __name__ == '__main__':
    main()
