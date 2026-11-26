# Attention U-Net and Ensemble Learning for Prostate MRI Lesion Segmentation and Gleason Grade Group Classification

Code accompanying the manuscript submitted to *BMC Artificial Intelligence*:
"Early Detection of Prostate Cancer Through the Integration of Attention U-Net and Ensemble Machine Learning Models" (Wamala J., Tsinda W., Obongloch J., Wasswa W., Nambalirwa D.).

## Data
PROSTATEx (SPIE-AAPM-NCI) collection, The Cancer Imaging Archive, DOI: 10.7937/K9TCIA.2017.MURS5CL, licensed CC BY 3.0. The data are not redistributed here; download them from TCIA with the NBIA Data Retriever and place them as described below.

## Repository layout (fill in to match the uploaded notebooks)
| File | Purpose |
|---|---|
| `Revised_Prostate_Pipeline.ipynb` | Complete revised pipeline: T2W loading with DICOM geometry, 10-mm spherical reference lesion masks, patient-level 70/10/20 split, Attention U-Net training with a separate validation set, segmentation metrics, lesion features, ensemble GGG classification (grouped 5-fold CV and held-out test) |
| `evaluate_dice.py` | Re-evaluation of the original model's Dice/IoU under several definitions |
| `report_splits.py` | Class distribution of the training and test sets of each classification experiment |
| `print_versions.py` | Prints the software environment |
| `requirements.txt` | Exact package versions |

## Reproducing
```
Open `Revised_Prostate_Pipeline.ipynb` in Google Colab (GPU runtime), set `BASE` to the folder holding the PROSTATEx data, and run all cells. All tables, figures, the trained model and `revision_results.json` are written to `BASE/revision_outputs/`.
```
Random seed for all splits and models: 42.

## Licence
`<choose, e.g. MIT>`
