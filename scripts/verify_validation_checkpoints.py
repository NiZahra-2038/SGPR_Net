"""Verify selected experimental checkpoints, provenance records, and replay anchors.

Run from a complete repository clone. No model deserialization or GPU is required.
"""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/experiments"
CKPT = ROOT / "checkpoints"
SEEDS = (42, 123, 3407)
STUDIES = {"regional_factorial": 4, "regional_sensitivity": 4,
           "target_centering": 2, "cross_backbone": 1}

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    manifest = sha(ROOT / "data/audited_manifests.zip")
    checked = 0
    for study, count in STUDIES.items():
        for seed in SEEDS:
            seed_dir = f"seed_{seed}"
            source = DATA / (study if study.startswith("regional_") else "final_validation/" + study) / seed_dir
            record = json.loads((source / "training_complete.json").read_text())
            cfg = record["config"]
            assert cfg["manifest"] == manifest and cfg["seed"] == seed
            assert json.loads((source / "config.json").read_text()) == cfg
            base = cfg.get("base_sha", cfg.get("backbone"))
            base_path = (CKPT / "fourllie" / seed_dir / "best.pt" if study == "cross_backbone"
                         else CKPT / seed_dir / "backbone.pt")
            assert sha(base_path) == base, (study, seed, "backbone")
            assert sha(CKPT / seed_dir / "refiner.pt") == cfg.get("original_head_sha", cfg.get("original_head"))
            marker = json.loads((source / "evaluation_complete.json").read_text())
            assert sha(source / "reserved_per_image.csv") == marker["sha"]
            assert sha(source / "training_complete.json") == marker["training_complete_sha"]
            assert len(record["checkpoint_sha"]) == count
            for arm, expected in record["checkpoint_sha"].items():
                assert sha(CKPT / "experiments" / study / seed_dir / (arm + "_best.pt")) == expected
                checked += 1
            if study == "regional_sensitivity":
                assert sha(CKPT / "experiments/regional_factorial" / seed_dir / "bounded_centered_best.pt") == cfg["control"]["sha"]
    assert checked == 33
    print("Verified all 33 validation-selected checkpoints, completion records, original backbone/head identities and sensitivity reference hashes.")
if __name__ == "__main__":
    main()
