"""Install audited index and frozen historical score inputs in the research workspace."""
import argparse
import hashlib
from pathlib import Path
import shutil

REPO=Path(__file__).resolve().parents[1]
FILES={
    "data/image_index.csv": "SGPR_Benchmark_StageI/image_index.csv",
    "data/historical/per_image.csv": "SGPR_Net_v5_Official_Benchmark/per_image.csv",
    "data/historical/provenance.json": "SGPR_Net_v5_Official_Benchmark/predictions/provenance.json",
}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--research-root",type=Path,default=Path("/content/drive/MyDrive/New_LLIE_Research"))
    args=p.parse_args()
    for src, dst in FILES.items():
        source=REPO/src
        target=args.research_root/dst
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if hashlib.sha256(target.read_bytes()).digest()!=hashlib.sha256(source.read_bytes()).digest():
                raise SystemExit(f"Existing file differs; refusing to overwrite {target}")
        else:
            shutil.copyfile(source,target)
        print(target)
if __name__=="__main__":
    main()
