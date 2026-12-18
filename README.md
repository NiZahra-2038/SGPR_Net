# SGPR-Net

**Progressive Low-Light Image Enhancement with Structural Guidance and Regional Refinement**

Research implementation for reproducing SGPR-Net, a paired low-light image restoration network integrating multiscale directional features, learned structural agreement, spatially aligned context, progressive residual reconstruction and adaptive regional refinement.

## Repository contents

- `sgpr/`: standalone final model architecture, native-size inference and image-quality metrics.
- `notebooks/01_train_three_seeds.ipynb`: original checkpoint-linked training protocol for seeds 42, 123 and 3407.
- `notebooks/02_comparative_evaluation.ipynb`: development checkpoint replay, reserved evaluation, comparative metrics and bootstrap intervals.
- `notebooks/03_component_ablation.ipynb`: structural input, agreement, context and progressive reconstruction ablations; direct refinement bypass.
- `notebooks/04_qualitative_seed42.ipynb`: qualitative component comparisons and error maps.
- `notebooks/05_qualitative_seeds123_3407.ipynb`: matched five-scene comparison grids for the other two trained seeds.
- `data/`: exact audited split archive, image index, frozen numerical scores filtered to the five manuscript comparators and recorded upstream repository metadata. No source images or third-party code are bundled in this directory.
- `checkpoints/`: validation-selected contextual backbone and regional-refinement checkpoint pairs for seeds 42, 123 and 3407; includes SHA-256 checksums and provenance.
- `scripts/`: workspace preparation, split/score verification and native-size comparator rescoring.

## Installation and standalone inference

Install PyTorch matching your hardware via the official PyTorch instructions, then:

```bash
git clone https://github.com/NiZahra-2038/SGPR_Net.git
cd SGPR_Net
python -m pip install -r requirements.txt
python scripts/verify_release.py
python -m unittest discover -s tests
```

The original qualitative CPU replay used PyTorch 2.14.1; the exact CUDA runtime can affect reproducibility. The dependency list is a compatibility starting point, not a fully locked environment.

Use the published **trusted** checkpoint pair for any one of the three seeds:

```bash
python -m sgpr.infer --input low.png --output enhanced.png \
  --backbone checkpoints/seed_42/backbone.pt \
  --refiner checkpoints/seed_42/refiner.pt --device cpu
```

The final model preserves input resolution, and does not use paired reference images at inference. The published checkpoint pairs are the exact validation-selected files used for the qualitative replay. See [`checkpoints/README.md`](checkpoints/README.md) for integrity checks. The remaining intermediate training and ablation checkpoints are not bundled; regenerate them with the notebooks for a complete training replay.

## Reproducing the study in Google Colab

1. Obtain the LOL-v1, LOL-v2 (Real and Synthetic) and LSRW (Huawei and Nikon) paired datasets according to their original access terms. Arrange them in `/content/drive/MyDrive/Image_Datasets` using the exact relative paths listed in `data/audited_manifests.zip`. The historical LSRW directory is spelled `LRSW` in the scripts. MEF is supplementary and not part of the five paired-subset paper results. The index contains its optional examples.
2. In Colab mount Drive, clone this repository and prepare the experiment workspace:

   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   !git clone https://github.com/NiZahra-2038/SGPR_Net.git /content/SGPR_Net
   !python /content/SGPR_Net/scripts/prepare_workspace.py
   ```

   Notebook code defaults to `/content/SGPR_Net` for the clone and the original Colab/Drive path namespace for dataset and run identities. Set `SGPR_REPO_ROOT` if the clone is elsewhere. `prepare_workspace.py` will not replace existing files with different bytes.
3. Open Notebook 01 and run all cells with a CUDA runtime. It trains three independent fits with the original schedule and saves validation-selected checkpoints. Existing compatible completed runs can be reused. Never manually change checkpoint manifest hashes or predecessor records.
4. Run Notebook 02. This first checks checkpoint lineage and validation replay, then evaluates the reserved paired set. Comparator scores are fixed, archived numerical outputs of previously evaluated published models, not new matched-seed retraining.
5. Run Notebook 03 with CUDA. If multiple comparative runs exist, set the environment variable `SGPR_BENCHMARK_RUN` to the exact intended completed run directory before running the notebook. For example, `os.environ["SGPR_BENCHMARK_RUN"] = "/content/drive/MyDrive/New_LLIE_Research/SGPR_Staged_Comparative_Evaluation/<run-id>"`.
6. Run Notebooks 04 and 05 (CPU or CUDA) after the ablation results are available. They verify per-image replay metrics before exporting qualitative panels.

Training and validation splits have 6,868 and 166 pairs; the reserved split contains 265 pairs. Group and decoded-image hash overlap checks are enforced by the notebooks. Scores are aggregated first within image groups, then per dataset, then equally across datasets. The archived outcomes were previously observed; comparisons and bootstrap intervals are exploratory, not confirmatory tests.

## Training configuration

| Optimization | Epochs | Steps/epoch | Batch | Initial LR |
|---|---:|---:|---:|---:|
| Initial backbone | 60 | 160 | 8 | 2e-4 |
| Output-oriented | 20 | 160 | 8 | 5e-5 |
| Contextual | 12 | 160 | 8 | 1e-4 |
| Regional refinement | 20 | 80 | 32 | 3e-4 |

Backbone patch/context size 128, refinement grid 16, correction limit 0.35, seeds 42/123/3407. AdamW, weight decay 1e-4, validation macro PSNR for checkpoint selection. Contextual optimization uses 2e-5 for retained trainable backbone parameters. The full architecture has 1,177,722 backbone and 77,642 refinement parameters.

## Comparator provenance

The archived comparator records contain numerical metrics for the original reserved set. The paper's main comparisons use SNR-Aware, Retinexformer, MambaLLIE, HVI-CIDNet and Multinex. See `data/comparators/` for recorded upstream repository/commit identifiers; these repositories and their weights remain separately licensed. The archived published score file is restricted to exactly these five methods (1,325 reserved-image rows); provenance records the source and filtered file hashes. To redo the upstream inferences, follow the original repositories' instructions and preserve native-resolution RGB arrays as `<prediction-root>/<model>/<id>.npy`; use `python -m scripts.score_comparators` to rescore. Those arrays and exact selected upstream weight files are not bundled. The main benchmark can reuse the frozen table without recreating the legacy models. Some optional comparative visual panels require those cached arrays.

## Citation and permissions

Research manuscript under preparation. No publication DOI or software license has been finalized here. Dataset and comparator licenses remain with their respective owners.
