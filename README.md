# SGPR-Net

**Adaptive Regional Refinement for Structure-Guided Low-Light Image Enhancement**

Research implementation for reproducing SGPR-Net, a paired low-light image restoration network integrating multiscale directional features, learned structural agreement, spatially aligned context, progressive residual reconstruction and adaptive regional refinement.

## Repository contents

- `sgpr/`: standalone final model architecture, native-size inference and image-quality metrics.
- `notebooks/01_train_three_seeds.ipynb`: original checkpoint-linked training protocol for seeds 42, 123 and 3407.
- `notebooks/02_comparative_evaluation.ipynb`: development checkpoint replay, reserved evaluation, comparative metrics and bootstrap intervals.
- `notebooks/03_component_ablation.ipynb`: structural input, agreement, context and progressive reconstruction ablations; direct refinement bypass.
- `notebooks/04_qualitative_seed42.ipynb`: qualitative component comparisons and error maps.
- `notebooks/05_qualitative_seeds123_3407.ipynb`: matched five-scene comparison grids for the other two trained seeds.
- `data/`: exact audited split archive, image index, frozen numerical scores for the five fixed-checkpoint comparators and three-seed FourLLIE evaluation; recorded upstream repository metadata. No source images or third-party code are bundled in this directory.
- `checkpoints/`: validation-selected contextual backbone and regional-refinement checkpoint pairs for seeds 42, 123 and 3407; includes SHA-256 checksums and provenance. The separately trained FourLLIE comparator checkpoints are in `checkpoints/fourllie/`.
- `scripts/`: workspace preparation, split/score verification, native-size comparator rescoring, and FourLLIE checkpoint evaluation.
- `notebooks/06_fourllie_evaluation.ipynb`: replay all three published FourLLIE checkpoints on the shared reserved evaluation split.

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

The final model preserves input resolution, and does not use paired reference images at inference. The published checkpoint pairs are the exact validation-selected files used for the qualitative replay. See [`checkpoints/README.md`](checkpoints/README.md) for integrity checks. Intermediate backbone-training and architectural-ablation checkpoints are not bundled. The additional regional-validation heads are bundled under `checkpoints/experiments/`; regenerate the complete training lineage with the notebooks for a full training replay.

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
4. Run Notebook 02. This first checks checkpoint lineage and validation replay, then evaluates the reserved paired set. The original notebook uses fixed archived scores for the five published comparators. For the updated seven-method manuscript comparison, use the FourLLIE extension below, which preserves those five fixed scores.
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

The archived comparator records contain numerical metrics for the original reserved set. The paper compares SGPR-Net with SNR-Aware, Retinexformer, MambaLLIE, HVI-CIDNet, Multinex and FourLLIE. See `data/comparators/` for recorded upstream repository/commit identifiers; these repositories and their weights remain separately licensed. The historical fixed-checkpoint score file is restricted to the five legacy methods (1,325 reserved-image rows); provenance records the source and filtered file hashes. To redo the upstream inferences, follow the original repositories' instructions and preserve native-resolution RGB arrays as `<prediction-root>/<model>/<id>.npy`; use `python -m scripts.score_comparators` to rescore. Those arrays and exact selected upstream weight files are not bundled. The updated benchmark can reuse the frozen historical table and the separate FourLLIE archive without recreating the legacy models. Some optional comparative visual panels require those cached arrays.

## FourLLIE three-seed evaluation

FourLLIE is a comparator, not part of SGPR-Net. The experiment uses the official architecture at commit `e569901585a0e445f3be5a0562b2a41562099b77`, an adapted trainer with random initialization, and the same reserved 265 paired images. The three FourLLIE runs used 60 epochs, 160 optimizer updates per epoch, batch size 8, microbatch 2, patch size 128, Adam (learning rate 1e-4), and validation macro-average PSNR for checkpoint selection. SGPR-Net follows its own documented schedule above; the remaining five comparators use fixed checkpoints.

| Seed | Selected epoch |
|---:|---:|
| 42 | 51 |
| 123 | 53 |
| 3407 | 58 |

| Dataset | FourLLIE PSNR (dB) | SGPR-Net PSNR (dB) |
|---|---:|---:|
| LOL-v1 | 18.45 | 18.80 |
| LOL-v2-Real | 20.66 | 19.80 |
| LOL-v2-Synthetic | 18.50 | 20.20 |
| LSRW-Huawei | 18.74 | 19.61 |
| LSRW-Nikon | 16.33 | 17.11 |
| Macro-average | 18.54 | 19.11 |

Mean macro SSIM: FourLLIE 0.667155; SGPR-Net 0.695974. The scene- and seed-paired macro PSNR difference is +0.570011 dB (SGPR-Net minus FourLLIE), with a descriptive 95% bootstrap interval [0.046353, 1.069099] dB.

- [Checkpoints and provenance](checkpoints/fourllie/README.md) — all three exact validation-selected `best.pt` files.
- [Archived results](data/comparators/fourllie/README.md) — per-image scores, per-seed scores, three-seed means and standard deviations, histories and complete seven-method comparison.
- [Colab evaluation](notebooks/06_fourllie_evaluation.ipynb) — native-resolution replay using the official source, without retraining.
- `python scripts/verify_fourllie.py` verifies saved scores and checkpoint hashes without GPU or source images.
- `python data/comparators/fourllie/paired_fourllie.py` recomputes the paired interval from the archived values.

## Additional regional refinement validation (Tables 8–18 in the final manuscript)

The original SGPR-Net and six-comparator benchmark are unchanged. These experiments examine the regional correction independently of the backbone; all use the original audited train/validation/reserved partitions and seeds 42, 123 and 3407.

| Study | New validation-selected heads | Notebook |
|---|---:|---|
| Boundedness/centering factorial | 12 | [07](notebooks/07_regional_constraint_ablation.ipynb) |
| Grid and correction-limit sensitivity | 12 | [08](notebooks/08_regional_grid_alpha_sensitivity.ipynb) |
| Target centering | 6 | [09](notebooks/09_unified_final_validation.ipynb) |
| Cross-backbone transfer and refitting | 3 | [09](notebooks/09_unified_final_validation.ipynb) |
| Complexity profiling (T4, FP32, three resolutions) | 0 | [09](notebooks/09_unified_final_validation.ipynb) |

The regional constraint and sensitivity configurations freeze the original SGPR backbone. Target centering compares matched uncentered bounded outputs under centered versus mean-restored targets. Direct FourLLIE transfer reuses the original corresponding SGPR head; the refitted variant learns a new head on frozen FourLLIE predictions. The three original full models are not replaced.

The archived cross-backbone macro PSNR gains are +0.2540 dB for direct transfer and +0.3286 dB for refitting; their descriptive paired 95% bootstrap intervals are [0.1954, 0.3155] and [0.2077, 0.4657] dB. Refitting versus direct transfer remains uncertain. Profiling counts only convolutional/linear MACs and uses the recorded Tesla T4 environment; it is not a complete FLOP count.

- [Experimental data, training provenance and CPU verification](data/experiments/README.md)
- [All 33 selected experimental head checkpoints and checksums](checkpoints/experiments/README.md)

From the repository root, verify the new assets without GPU or dataset access:

```bash
python scripts/verify_validation_checkpoints.py
python data/experiments/regional_factorial/verify_factorial.py
python data/experiments/regional_sensitivity/verify_sensitivity.py
python data/experiments/final_validation/verify_final.py
```

For model reproduction, run Notebooks 07–09 in the documented order after the original training and evaluation runs. Their checkpoint lineage checks refer to the original Colab/Drive run directory and require the complete predecessor records, not just the published final backbone/refiner files. The provided checkpoint files are exact validation-selected research outputs rather than independent pretrained full restoration models. Optimizer-resume states, dataset images and cached predictions are not published.

## Citation and permissions

Research manuscript under preparation. No publication DOI or software license has been finalized here. Dataset and comparator licenses remain with their respective owners.


