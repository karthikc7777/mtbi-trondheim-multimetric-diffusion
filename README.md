# Multimetric white matter diffusion after mild traumatic brain injury (Trondheim mTBI cohort)

Analysis code for:

> Chary K, *et al.* Distributed white matter diffusion deviations and functional outcome after mild traumatic brain injury: a longitudinal multimetric cohort study. *Submitted to NeuroImage: Clinical* (2026).

The study compares fractional anisotropy (FA), free-water-corrected FA (FW-FA) and fixel-based fibre density (FD) in participants with mild traumatic brain injury (mTBI) and matched controls at 72 hours, 3 months and 12 months after injury. It relates individual normative deviations to the Glasgow Outcome Scale-Extended (GOSE). Mean diffusivity (MD) and free-water-corrected MD (FW-MD) were exploratory comparators.

## Data availability

**No participant data are included in this repository.** Individual-level imaging and clinical data from the Trondheim mTBI follow-up study cannot be shared publicly under the study's ethical approval (Regional Committee for Medical and Health Research Ethics, REK 2013/754) and applicable data-protection law. Anonymised data may be made available on reasonable request to qualified investigators, subject to ethical approval and a data-sharing agreement (see the Data availability statement in the article).

The scripts are provided so that the analyses can be inspected and applied to other datasets. They will not run without access to the data.

## Repository structure

| Folder | Contents | Manuscript section |
|---|---|---|
| `scripts/01_preprocessing` | Diffusion preprocessing, fixel-based analysis (FD) and free-water fitting (FW-FA, FW-MD) | Methods 2.3; Supplementary S1 |
| `scripts/02_regional_extraction` | JHU ICBM-DTI-81 atlas propagation and whole-ROI extraction (43 ROIs; voxel masks for tensor metrics, fixel masks for FD) | Methods 2.3 |
| `scripts/03_cross_sectional` | Whole-brain fixel-wise inference (CFE), ROI group comparisons with bootstrap CIs, element-wise effect sizes (ModelArray) | Methods 2.5.1; Results 3.1 |
| `scripts/04_longitudinal` | Bayesian group × time mixed-effects models (brms), ROI selection, log-scale and motion sensitivity refits | Methods 2.5.2; Results 3.2; Supplementary S2, S7 |
| `scripts/05_normative_outcome` | Normative models, direction-aligned composites, Mahalanobis distance, GOSE associations | Methods 2.5.3; Results 3.3–3.4; Supplementary S3–S5 |
| `scripts/06_classification` | Nested cross-validated classification and corrected resampled *t*-tests | Methods 2.5.4; Supplementary S6 |
| `scripts/07_motion_qc` | Eddy QC exclusions and head-motion analyses | Supplementary S7; Table S16 |
| `scripts/08_figures` | Figure generation | Figures 2–5; Figures S1–S5 |

<!-- SCRIPT TABLE: filled in once the final script list is confirmed -->

## Software

Versions used for the published analyses:

- **Image processing:** MRtrix3 v3.0.4 (preprocessing, template construction, fixel derivation) and v3.0.7 (fixel smoothing and statistical inference); FSL v6.0.7.18; ANTs v2.1.0; DIPY v0.15.0 (free-water elimination model)
- **R 4.5.3:** brms 2.23.0 (rstan 2.32.7), emmeans 2.0.3, posterior 1.7.0, tidyverse 2.0.0, ModelArray 0.1.5. See `R_packages.txt`.
- **Python 3.11.15:** scikit-learn 1.8.0, NumPy 2.4.6, SciPy 1.17.1, pandas 2.3.3, matplotlib 3.9.1, nilearn 0.13.1. See `requirements.txt`.

Random seeds are fixed in the scripts for cross-validation splits, bootstrap resampling and Bayesian sampling.

## Usage

1. Copy `config/paths.example.sh` to `config/paths.sh` and set the paths to your data.
2. Run `source config/paths.sh`. Scripts read `MTBI_ROOT`, `MTBI_DERIV` and `MTBI_OUT` from the environment.
3. Run the scripts in folder order (`01` → `08`). Each script's header describes its inputs and outputs.

## Licence

Code is released under the MIT Licence (see `LICENSE`).

## Citation

If you use this code, please cite the article above. Citation details will be updated on publication.
