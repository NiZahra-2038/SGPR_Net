# Three-seed FourLLIE and SGPR-Net evaluation archive

- `perimage.csv`: 1,590 rows = 265 reserved pairs × 2 methods × 3 seeds. Historical reserved IDs use four digits.
- `seed.csv`: dataset-level and macro scores per method and seed.
- `mean.csv`: three-seed means and sample standard deviations.
- `seven_method_comparison.csv`: combines the two independently trained methods with the five fixed-checkpoint comparators without inventing seed-level variance for the latter.
- `seed_*/`: unmodified FourLLIE training history, validation-selected per-image validation scores, reserved scores and reserved summary; original run IDs use five digits. Match dataset, group and image to the audited index, not the ID suffix alone.
- `paired_fourllie.py`: 10,000-iteration paired scene- and seed-resampling descriptive bootstrap calculation.

Verify with `python scripts/verify_fourllie.py` at the repository root. The full archived predictions and source images are not included; the checkpoint-based evaluation script regenerates scores when the datasets and pinned upstream architecture are supplied. The archived predictions were evaluated at original resolution without reference-dependent brightness adjustment.
