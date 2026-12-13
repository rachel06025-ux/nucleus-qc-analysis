# Nucleus QC & Morphological Analysis

Automated quality control and morphological analysis pipeline for cell nucleus microscopy images.

## Pipeline Structure

- qc/ - Quality control filter (v6)
- segmentation/ - Otsu segmentation
- morphology/ - Feature extraction and statistics
- embeddings/ - DinoV2 preprocessing and extraction
- classification/ - Logistic regression classifiers
- ellipse/ - Ellipse crop texture analysis
- regression/ - Ridge and CatBoost regression

## Classification Results (good vs invaginated)

| Method | Accuracy | AUC |
|--------|----------|-----|
| Morphology 6 features | 0.860 | 0.873 |
| Morphology + folds 12 features | 0.940 | 0.958 |
| DinoV2 ViT-L/14 | 0.913 | 0.977 |
