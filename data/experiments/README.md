# Regional-refinement experimental evidence

The final manuscript's additional experiments use the audited five benchmark subsets and three seeds. These files preserve the raw per-image metrics, per-seed and aggregate scores, diagnostics, paired comparisons, training histories, evaluation completion markers and validation checkpoint identity records.

- regional_factorial: four matched forward-constraint variants and reference replay.
- regional_sensitivity: grid coarsening and correction-limit sensitivity with the matched factorial reference.
- final_validation/target_centering: matched supervision contrast.
- final_validation/cross_backbone: frozen FourLLIE direct transfer and refitting.
- final_validation/profiling: measured T4 results, configuration and SHA-256.

The two reference CSVs at this directory's root preserve the original component-ablation and seven-method experimental records required for the verification scripts. All empirical comparisons remain descriptive. The original comparator benchmark is unmodified.

Run the four CPU verification commands in the repository root README. GPU results and full model inference were not independently rerun during publication; the published checkpoint hashes, stored metrics, paired statistics and replay anchors are verified. No raw dataset images, cached model predictions, or resume optimizer states are included.
