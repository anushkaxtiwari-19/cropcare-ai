# CropCare AI — Dataset Resource Pack

This ZIP collects dataset links and preparation resources. **It does not contain the actual image datasets**; download each dataset from its source.

## Recommended order
1. Start with PlantVillage.
2. Inspect the New Plant Diseases Dataset before combining it; check for overlapping images and compatible labels.
3. Consider PlantDoc for evaluation on more natural backgrounds.
4. Add crop-specific datasets only for crops you intend to support.
5. Keep crop/weed detection and satellite crop-type detection as separate tasks.

## Files
- `dataset_links.csv`: all links in spreadsheet-friendly form.
- `dataset_manifest.json`: structured dataset list.
- `prepare_dataset.py`: inventories images in an extracted folder-based dataset.
- `TRAINING_CHECKLIST.md`: pre-training checks.

## Suggested layout
CropCareAI/
  data/
    raw/
      plantvillage/
      new_plant_diseases/
      plantdoc/
    processed/
  training/
  backend/models/

Review dataset licenses/terms and class labels. Keep a held-out test set and avoid data leakage. Do not report metrics until evaluation has actually run.

For Kaggle downloads, sign in and review the terms. Official API documentation: https://www.kaggle.com/docs/api. Never commit Kaggle tokens or credentials.

This pack does not claim any dataset is already downloaded or any model is trained.
