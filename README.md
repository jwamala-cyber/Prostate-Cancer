# Attention U-Net segmentation and ensemble classification of prostate lesions on biparametric MRI (PROSTATEx)

Complete analysis code for the manuscript submitted to *BMC Artificial Intelligence*:

> Wamala J., Tsinda W., Obongloch J., Wasswa W., Nambalirwa D. **Attention U-Net Segmentation and Ensemble Machine Learning Classification of Prostate Lesions on Biparametric MRI: A Patient-Level Evaluation on the PROSTATEx Dataset.**

The repository contains everything needed to reproduce every number, table and figure in the manuscript: data loading and preprocessing, the patient-level split, training and evaluation of the Attention U-Net, lesion feature extraction, the cross-validated classification experiments and the integrated test-set analysis. The results files of the reported run are included in `results/`.

**Research use only.** The models are not validated for clinical use (see the Limitations section of the manuscript).

## Repository contents

| Path | Purpose |
|---|---|
| `prostate_mri_pipeline_v2.ipynb` | **Main analysis notebook (Google Colab, GPU).** Loads T2W and ADC volumes, resamples ADC onto the T2W grid, builds the patient-level 70/10/20 split, trains the two-channel Attention U-Net, computes all segmentation metrics, extracts lesion features, runs the classification experiments and the integrated test-set analysis, and writes all tables and figures. |
| `mp_pipeline_v2.py` | The same code as the notebook in plain-text (percent-cell) format, for review and version control (SHA-256 prefix `49a0ce74ce54`). |
| `classification_cv.py` | Stand-alone classification analysis from the saved feature table (CPU, about 2 min). Reproduces Table 3 and the nested operating-point analysis (threshold chosen inside each training fold for a sensitivity of at least 0.80). |
| `tools/make_unified_findings.py` | Builds `Unified-Findings.csv` (lesion position and zone) from the official TCIA file `ProstateX-Findings-Train.csv`. |
| `figures/draw_attention_unet_diagram.py` | Draws Figure 3 (network architecture). |
| `results/` | Outputs of the reported run: `results_v2.json` (all metrics and package versions), `patient_split.json` (patient IDs of each set), `table_split.csv` (Table 1), `table_segmentation_v2.csv` (Table 2), `training_history_v2*.csv` (learning curves, Figure 5), `lesion_features_v2.csv` (34 features per lesion), `integrated_test_v2.csv`, `classification_cv_results.json` (Table 3 and operating points) and the figures. |
| `legacy/` | Scripts used to re-examine the analysis of the original submission (Dice definition, class distributions of the original splits, first corrected pipeline). They are kept for transparency and are not needed to reproduce the revised results. |
| `requirements.txt` | Exact package versions of the reported run. |

## Data

The imaging data are public and are **not** redistributed here.

1. **PROSTATEx / PROSTATEx-2** (SPIE-AAPM-NCI challenges), The Cancer Imaging Archive, doi:[10.7937/K9TCIA.2017.MURS5CL](https://doi.org/10.7937/K9TCIA.2017.MURS5CL), CC BY 3.0. From the TCIA collection page download the lesion-information files `ProstateX-Findings-Train.csv` (PROSTATEx) and `ProstateX-2-Findings-Train.csv` (PROSTATEx-2, histopathological Gleason Grade Group).
2. **PROSTATEx_masks** (Cuocolo et al., *Eur J Radiol* 2021;138:109647), <https://github.com/rcuocolo/PROSTATEx_masks>, CC BY 4.0: T2W and ADC volumes (NIfTI), expert lesion contours, `PROSTATEx_Classes.csv` and `Image_list.csv`. The notebook clones this repository automatically.

Create `Unified-Findings.csv` with

```
python tools/make_unified_findings.py ProstateX-Findings-Train.csv Unified-Findings.csv
```

and place it, together with `ProstateX-2-Findings-Train.csv`, in a Google Drive folder (default: `MyDrive/Prostate Cancer`; change `BASE` in the notebook if needed).

## Reproducing the results

**Full pipeline (segmentation and classification).** Open `prostate_mri_pipeline_v2.ipynb` in Google Colab, select a GPU runtime (the reported run used an NVIDIA T4), and run all cells. Allow Google Drive access when asked. Outputs are written to `BASE/revision_outputs_v2/`.

**Classification only (no GPU, no images).**

```
pip install -r requirements.txt
python classification_cv.py --features results/lesion_features_v2.csv --out results
```

## Methods in brief

* **Cohort:** 198 PROSTATEx training patients with readable T2W and ADC volumes, 295 expert-contoured lesions (74 clinically significant); 110 lesions from 98 patients with histopathological GGG from PROSTATEx-2 (GGG 1: 36, GGG 2: 40, GGG ≥3: 34).
* **Preprocessing:** ADC resampled onto the T2W grid in scanner coordinates (SimpleITK, linear); T2W clipped at the 1st/99th percentile and scaled to [0, 1]; ADC divided by 3000 × 10⁻⁶ mm²/s; slices resized to 256 × 256 and centrally cropped to 160 × 160.
* **Split:** by patient, 70/10/20 (138/20/40 patients), random seed 42; no patient appears in more than one set. The validation set selects the training epoch; the test set is used once.
* **Segmentation:** two-channel 2D Attention U-Net (64–512 filters, three attention gates), BCE + soft Dice loss, Adam (3 × 10⁻⁴), batch 16, flip and intensity augmentation, up to 100 epochs, early stopping (patience 20) on the validation Dice of lesion-containing slices.
* **Segmentation metrics:** one implementation for all sets, on masks thresholded at 0.5, without a smoothing term: Dice and IoU averaged over lesion-containing slices and pooled over all pixels, lesion-level detection, false-positive regions and the fraction of lesion-free slices with false-positive pixels.
* **Classification:** 34 first-order, GLCM, size and zone features from T2W and ADC; median imputation, standardisation and selection of 15 features (ANOVA F) inside each training fold; soft-voting ensemble of random forest, RBF-SVM and XGBoost; ADC-only logistic regression as reference; 5 × patient-grouped stratified 5-fold cross-validation; bootstrap 95% CI of the AUC.

## Main results (reported run)

| Analysis | Result |
|---|---|
| Segmentation, test (40 patients) | Dice 0.26 (lesion-containing slices); 38/60 lesions (63%) and 12/15 clinically significant lesions (80%) detected; 319 false-positive regions (about 8 per patient) |
| Clinical significance (295 lesions) | Ensemble AUC 0.75 (95% CI 0.69–0.82); sensitivity 0.36 / specificity 0.91 at threshold 0.5; sensitivity 0.81 / specificity 0.54 at the nested threshold; ADC-only AUC 0.72 |
| GGG 1 vs ≥2 (110 lesions) | AUC 0.52 (95% CI 0.45–0.70), not better than chance |
| GGG 1 / 2 / ≥3 | Quadratic-weighted κ −0.07, not better than chance |

## Software

Python 3.13.16, TensorFlow 2.21.0, Keras 3.13.2, scikit-learn 1.6.1, XGBoost 3.4.1, SimpleITK 2.5.8, NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, OpenCV 4.14.0, scikit-image 0.25.2, Matplotlib 3.10.0. Random seed 42 throughout. GPU training on TensorFlow is not bit-wise deterministic, so a re-run can give slightly different segmentation values; the classification script is deterministic.

## Licence and citation

Code: MIT licence (see `LICENSE`). Data remain under their original licences (PROSTATEx CC BY 3.0; PROSTATEx_masks CC BY 4.0); please cite Litjens et al. (2014, 2017), Armato et al. (2018), Clark et al. (2013) and Cuocolo et al. (2021) when using them. If you use this code, please cite the manuscript above (see `CITATION.cff`).
