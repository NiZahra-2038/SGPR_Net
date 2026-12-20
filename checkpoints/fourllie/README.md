# FourLLIE comparator checkpoints

Exact validation-selected files from the three independent FourLLIE random-initialization runs: seeds 42, 123, and 3407. These are **not** the upstream published pretrained weights or SGPR-Net checkpoints. Upstream source: https://github.com/wangchx67/FourLLIE at commit `e569901585a0e445f3be5a0562b2a41562099b77`. The weights were produced by the research team's adapted trainer. No third-party source code is included.

Each `seed_*/best.pt` stores the original checkpoint container; `complete.json` and `prediction_provenance.json` preserve the exact configuration, selected epoch and file hashes. The evaluator extracts the `model` state dictionary with PyTorch's weights-only loader. Verify before loading.

```bash
cd checkpoints/fourllie
sha256sum -c SHA256SUMS
```

See the repository root README for the evaluation command and dependency instructions. Full source datasets and generated predictions are not distributed; access them according to their original terms.
