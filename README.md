# Multimetric white matter diffusion after mild traumatic brain injury (Trondheim mTBI cohort)

Analysis code for:

> Chary K, *et al.* Distributed normative deviations in white matter diffusion and functional outcome after mild traumatic brain injury: a longitudinal multimetric cohort study. *Submitted to NeuroImage: Clinical* (2026).

The study compares fractional anisotropy (FA), free-water-corrected FA (FW-FA) and fixel-based fibre density (FD) in participants with mild traumatic brain injury (mTBI) and matched controls at 72 hours, 3 months and 12 months after injury. It relates individual normative deviations to the Glasgow Outcome Scale-Extended (GOSE). Mean diffusivity (MD) and free-water-corrected MD (FW-MD) were exploratory comparators.

## Data availability

**No participant data are included in this repository.** Individual-level imaging and clinical data from the Trondheim mTBI follow-up study cannot be shared publicly under the study's ethical approval (Regional Committee for Medical and Health Research Ethics, REK 2013/754) and applicable data-protection law. Anonymised data may be made available on reasonable request to qualified investigators, subject to ethical approval and a data-sharing agreement (see the Data availability statement in the article).

The scripts are provided so that the analyses can be inspected and applied to other datasets. They will not run without access to the data.

## Repository structure

| Folder | Contents | Manuscript section |
|---|---|---|
| `scripts/01_preprocessing` | FOD-guided registration of participants to the time-point-specific templates (preprocessing, fixel derivation and free-water fitting are described in the Methods) | Methods 2.3; Supplementary S1 |
| `scripts/02_regional_extraction` | JHU ICBM-DTI-81 atlas propagation and whole-ROI extraction (43 ROIs; voxel masks for tensor metrics, fixel masks for FD) | Methods 2.3 |
| `scripts/03_cross_sectional` | Element-wise GLMs and effect sizes (ModelArray), ROI group comparisons with bootstrap CIs, dissociation and focality maps | Methods 2.5.1; Results 3.1 |
| `scripts/04_longitudinal` | Bayesian group × time mixed-effects models (brms), ROI selection, log-scale and motion sensitivity refits | Methods 2.5.2; Results 3.2; Supplementary S2, S7 |
| `scripts/05_normative_outcome` | Normative models, direction-aligned composites, Mahalanobis distance, GOSE associations | Methods 2.5.3; Results 3.3–3.4; Supplementary S3–S5 |
| `scripts/06_classification` | Nested cross-validated classification and corrected resampled *t*-tests | Methods 2.5.4; Supplementary S6 |
| `scripts/07_motion_qc` | Eddy QC exclusions and head-motion analyses | Supplementary S7; Table S16 |
| `scripts/08_figures` | Figure generation | Figures 2–5; Figures S1–S5 |

## Scripts

| Script | Purpose | Reported in |
|---|---|---|
| **01_preprocessing** | | |
| `coregistering_subjects_template_cross_sectional_MRtrix.sh` | FOD-guided nonlinear registration of each participant to the time-point-specific FOD template (`mrregister`), transformation to template space (`mrtransform`) and registration QC (mean absolute error) | Methods 2.3; Supplementary S1 |
| *(not included)* | Diffusion preprocessing, response functions, FOD templates and fixel derivation followed the MRtrix3 multi-tissue fixel-based analysis tutorial; free-water maps were fitted with DIPY (see Methods 2.3 and Supplementary S1) | Methods 2.3; Supplementary S1 |
| **02_regional_extraction** | | |
| `make_JHU_fixel_masks_via_FAtemplate.sh` | Registration of each time point's FA reference to the JHU ICBM-FA template (ANTs SyN), propagation of the JHU labels to template space and conversion to fixel masks | Methods 2.3 |
| `extract_FA_ROI_masks_from_warped_JHU.sh` | Binary voxel masks for the 43 ROIs from the warped JHU labels | Methods 2.3 |
| `crop_subject_fixels_to_JHU_masks_v2.sh` | Participant fixel data restricted to each ROI's fixel mask | Methods 2.3 |
| `smooth_JHU_fixels_with_connectivity_tck_sifted.sh` | Connectivity-based fixel smoothing within ROIs using the SIFT-filtered tractogram | Methods 2.5.1 |
| `build_crosssectional_roi_means.py` | Whole-ROI means of FA, FW-FA and FD per participant and time point (43 JHU ROIs) | Methods 2.3 |
| `build_crosssectional_roi_means_MD_FWMD_MRupdate.py` | As above for MD and FW-MD | Methods 2.3 |
| **03_cross_sectional** | | |
| *(not included)* | Whole-brain fixel-wise FD inference with connectivity-based fixel enhancement (`fixelcfestats`, MRtrix3) on the SIFT-filtered tractogram, as described in Supplementary S1 | Methods 2.5.1; Supplementary S1 |
| `modelarray_voxels_v2.sh`, `modelarray_voxels_fwe_v2.sh` | Element-wise GLMs for FA/MD and FW-FA/FW-MD (ModelArray) | Methods 2.5.1; Table S4 |
| `modelarray_voxels_fwe_00admission_MRupdate_no1158_v2.sh` | 72-hour FW-FA/FW-MD re-run with one participant excluded | Methods 2.5.1 |
| `modelarray_smooth_v3.sh` | Fixel-wise FD GLMs with smoothing (ModelArray) | Methods 2.5.1; Table S4 |
| `summarize_voxels_gt_d_v2.sh`, `summarize_voxels_gt_d_fwe_v2.sh`, `summarize_fixels_gt_d_v2.sh` | ROI summaries of element-wise effect sizes | Figure 2; Table S4 |
| `roi_bootstrap_cohens_d.py` | Whole-ROI Cohen's *d* with participant-level bootstrap CIs and FDR | Results 3.1; Table S5 |
| `make_overlay_maps_from_roi_results.py`, `regenerate_fd_focality_roi_summary.sh` | Dissociation and focality maps | Figure 3; Figure S1 |
| **04_longitudinal** | | |
| `build_wholeROI_longitudinal_inputs.py` | Whole-ROI longitudinal inputs (530 participant × time point combinations) | Methods 2.5.2 |
| `brms_FA_longitudinal_wholeROI.R`, `brms_FWFA_longitudinal_wholeROI.R`, `brms_FD_longitudinal_wholeROI.R` | Bayesian group × time mixed-effects models per ROI | Methods 2.5.2; Supplementary S2 |
| `audit_and_refit_flagged_FA_8000.R`, `refit_flagged_FD_FWFA_8000.R`, `refit_FD_body_CC_8000.R`, `audit_remaining_16_longitudinal.R` | Convergence audit and refits with more iterations | Table S6C |
| `finalise_wholeROI_longitudinal.R`, `assemble_postrefit_longitudinal_results.R` | Final diagnostics and assembled results | Table S6C |
| `extract_wholeROI_crosssectional_d_from_brms.R` | ROI selection by cross-sectional effect size | Table S6A |
| `longitudinal_selected_ROI_FDR.R` | Group × time contrasts with FDR correction | Results 3.2; Table S6B (A–C) |
| `longitudinal_three_ROI_EMMs.R` | Estimated marginal means and group-gap decomposition | Table S6B (D–E); Figure S3 |
| `logscale_and_MRupdate_sensitivity.R` | Log-scale refits and scanner-update distribution | Table S6B (F) |
| `brms_motion_sensitivity.R` | Group × time models with time-varying motion covariates | Table S16D |
| **05_normative_outcome** | | |
| `normative_zscores_baseline_forward_crosssectional_v2.py`, `normative_zscores_MD_FWMD_baseline_forward_crosssectional_v2.py` | Baseline-forward normative models and Z-scores | Methods 2.5.3; Supplementary S3 |
| `composite_gose_topN_and_all43_robustness_MRupdate.py` | Direction-aligned composites and comparators | Methods 2.5.3; Supplementary S4 |
| `gose3_composite_associations.py`, `gose12_composite_associations.py` | Composite associations with 3- and 12-month GOSE | Results 3.3–3.4; Figure 4; Tables S7, S11 |
| `gose3_exploratory_MD_FWMD_composites_72h_3m.py` | Exploratory MD/FW-MD composites | Table S7C |
| `all_roi_and_composite_gose_analysis.py` | All-ROI univariate GOSE associations | Table S8 |
| `make_fixed_top15_per_metric_rois_72h_3m_MRupdate.py`, `mad_gose3_top15_72h_3m_MRupdate.py` | Mahalanobis distance analyses | Supplementary S5; Table S9 |
| `gose12_improvement_analysis.py`, `gose12_decline_analysis.py` | GOSE transitions between 3 and 12 months | Table S12A–B |
| `build_72h_only_composites.py` | 72-hour-only composite sensitivity analysis | Table S14 |
| `composite_correlations.py` | Correlations between metric composites | Table S15 |
| `FigureS4_FD_PTA_association.py` | FD composite and PTA category | Figure S4 |
| **06_classification** | | |
| `gose3_within_fold_ML_all_metrics_72h_3m.py`, `gose12_within_fold_ML_all_metrics_72h_3m.py` | Nested cross-validated classification with fold-specific composites | Methods 2.5.4; Supplementary S6; Tables S10–S11 |
| `corrected_resampled_ttest.py` | Corrected resampled *t*-test for ΔAUC | Supplementary S6; Table S10 |
| `combined_metric_ML.py` | Models combining FA, FW-FA and FD composites | Table S15 |
| **07_motion_qc** | | |
| `motion_analyses.py` | QC exclusions, group differences in motion, motion-adjusted associations | Supplementary S7; Table S16 |
| **08_figures** | | |
| `Figure2_group_effects.py` | Figure 2 | |
| `Figure3_FigureS1_overlays.py` | Figure 3 and Figure S1 | |
| `Figure4_composite_outcome.py` | Figure 4 | |
| `Figure5_classification_3m_GOSE.py` | Figure 5 | |
| `FigureS2_longitudinal_heatmap.py`, `FigureS3_group_differences.py`, `FigureS5_classification_12m_GOSE.py` | Figures S2, S3 and S5 | |


## Software

Versions used for the published analyses:

- **Image processing:** MRtrix3 v3.0.4 (preprocessing, template construction, fixel derivation) and v3.0.7 (fixel smoothing and statistical inference); FSL v6.0.7.18; ANTs v2.1.0; DIPY v0.15.0 (free-water elimination model)
- **R 4.5.3:** brms 2.23.0 (rstan 2.32.7), emmeans 2.0.3, posterior 1.7.0, tidyverse 2.0.0, ModelArray 0.1.5. See `R_packages.txt`.
- **Python 3.11.15:** scikit-learn 1.8.0, NumPy 2.4.6, SciPy 1.17.1, pandas 2.3.3, matplotlib 3.9.1, nilearn 0.13.1. See `requirements.txt`.

Random seeds are fixed in the scripts for cross-validation splits, bootstrap resampling and Bayesian sampling.

## Usage

The scripts refer to the project root as `/path/to/mTBI_Trondheim`. To run them on your own data, replace this placeholder with your project path, for example:

```bash
grep -rl "/path/to/mTBI_Trondheim" scripts | xargs sed -i 's#/path/to/mTBI_Trondheim#/your/project/root#g'
```

Run the scripts in folder order (`01` → `08`). Each script's header describes its inputs and outputs. Folder names within the project root (e.g. `00-admission`, `03-months`, `12-months`) follow the layout used in the original analysis.

## Licence

Code is released under the MIT Licence (see `LICENSE`).

## Citation

If you use this code, please cite the article above. Citation details will be updated on publication.
