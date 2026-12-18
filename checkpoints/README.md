# SGPR-Net trained checkpoints

These six original PyTorch checkpoint archives are the validation-selected contextual backbone and regional-refinement pairs for the three independently trained full models (seeds 42, 123 and 3407). The SHA-256 hashes match the files recorded in the verified qualitative replay provenance. The original archives also retain their saved training metadata and are not newly exported weights.

Each `seed_<seed>/backbone.pt` corresponds to the final contextual backbone `best.pt`; each `seed_<seed>/refiner.pt` is its matching regional-refinement `best.pt`. Use the two files from the same seed. No intermediate or ablation checkpoints, comparator weights, or source images are provided here.

Verify integrity from the repository root:

```bash
cd checkpoints
sha256sum -c SHA256SUMS
cd ..
```

Run inference (change the seed in both paths if desired):

```bash
python -m sgpr.infer --input low.png --output enhanced.png \
  --backbone checkpoints/seed_42/backbone.pt \
  --refiner checkpoints/seed_42/refiner.pt --device cpu
```

For notebook-based full training replay, see the repository README; these final pairs alone do not include the entire training lineage.
