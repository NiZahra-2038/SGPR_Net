# Regional-validation checkpoint archive

This directory contains the exact **33 validation-selected experimental head checkpoints** produced by the final regional validation experiments. They do not replace the original three SGPR-Net or FourLLIE checkpoint sets.

| Directory | Seeds | Heads/seed | Total |
|---|---|---:|---:|
| regional_factorial | 42, 123, 3407 | 4 | 12 |
| regional_sensitivity | 42, 123, 3407 | 4 | 12 |
| target_centering | 42, 123, 3407 | 2 | 6 |
| cross_backbone | 42, 123, 3407 | 1 | 3 |

The sensitivity reference grid16_alpha035 reuses the matching factorial bounded_centered checkpoint. The direct-transfer condition reuses each original corresponding SGPR refiner. There is therefore no extra checkpoint for either of these reference conditions.

Original checkpoint containers are preserved byte-for-byte; no optimizer-resume last.pt archives are included. Verify before loading. Each head is tied to the corresponding frozen backbone, output transform and training configuration. The ordinary SGPR-Net inference command is intended only for the original backbone/refiner pair, not arbitrary ablation heads. Use the corresponding notebooks (07–09) for these variants and the exact checkpoint-selection records in data/experiments.

From the repository root:
```bash
python scripts/verify_validation_checkpoints.py
(cd checkpoints/experiments && sha256sum -c SHA256SUMS)
```
