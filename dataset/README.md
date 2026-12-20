# SortBot AI — Dataset Documentation

## 1. Source Dataset

- **Dataset:** TrashNet (`dataset-resized.zip`)
- **Original Repository:** https://github.com/garythung/trashnet
- **Direct Download:** https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip
- **Raw Archive Location:** `dataset/raw/trashnet_dataset.zip`
- **Extracted Location:** `dataset/raw/dataset-resized/`

The original TrashNet dataset contains six categories:
`cardboard`, `glass`, `metal`, `paper`, `plastic`, and `trash`.

## 2. Selected Categories

SortBot AI uses **exactly four categories** for model training, evaluation, and application inference:

1. `cardboard` (Cardboard)
2. `glass` (Glass)
3. `metal` (Metal)
4. `plastic` (Plastic)

The `paper` and `trash` folders are excluded from training and evaluation.

## 3. Processed Dataset Split

The four selected categories from `dataset/raw/dataset-resized/` are split into:

- `dataset/processed/train/` (70%)
- `dataset/processed/validation/` (15%)
- `dataset/processed/test/` (15%)

A reproducible stratified split (`random_state=42`) is used so that all four categories are proportionally represented in each split with zero data leakage between `train`, `validation`, and `test`.

## 4. Using in Kaggle Notebooks

If training on Kaggle:
1. Upload or attach the TrashNet dataset (or the `dataset/processed/` folder).
2. Update `DATASET_DIR` in `notebooks/SortBot_AI_Training.ipynb` to point to the Kaggle input directory (e.g., `/kaggle/input/...`).
