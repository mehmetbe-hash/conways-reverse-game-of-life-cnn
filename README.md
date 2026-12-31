---
title: Conway's Reverse Game of Life (2D-CNN)
emoji: 🧬
colorFrom: blue
colorTo: indigo
sdk: streamlit
app_file: app.py
pinned: false
---

# Conway's Reverse Game of Life — 5-Layer 2D-CNN

Interactive Streamlit application for **Conway's Reverse Game of Life 2020**, powered by a 5-layer 2D Convolutional Neural Network (`cnn_delta1.keras`).

## Highlights
- **Model:** 5-layer 2D-CNN (`cnn_delta1.keras`) hosted in this Space for reproducible inference.
- **Submission Validation:** Verified `submission.csv` schema matching `sample_submission.csv` (`50,000` rows, `626` columns, `0` nulls, integer `0/1` values).
- **Kaggle Status Note:** Notebook Version #4 completed (`Successful`), while platform competition evaluation/rerun returned `Failed`; validation proofs are documented in the repository.
- **Source Code & Deployment:** Paired with GitHub (`mehmetbe-hash/conways-reverse-game-of-life-cnn`) and planned Streamlit Community Cloud deployment.


# Conway's Reverse Game of Life 2020

Reconstructing 25×25 initial toroidal Game of Life configurations (`start_0`–`start_624`) from observed ending states (`stop_0`–`stop_624`) and `delta`.

## Key Results (`delta == 1`)
- **DecisionTreeClassifier (baseline):** ~0.7496 accuracy (~0.2504 error)
- **5-Layer CNN (`cnn_delta1.keras`):** ~0.8333 accuracy (~0.1667 error)
- **Submission:** `submission.csv` generated with shape `(50000, 626)` and `0` null values using chunked inference on an 8 GB RAM setup.

## Local Files
- `cnn_delta1.keras`: Saved 5-layer CNN model for `delta == 1`
- `submission.csv`: Kaggle submission file
- `app.py`: Streamlit app for interactive 25×25 inference
- `requirements.txt`: Python dependencies

## Run Streamlit Locally
```bash
pip install -r requirements.txt
streamlit run app.py
