# DecodeLabs · Project 2 — Supervised Learning

A full Supervised Learning pipeline built with **Streamlit** and **Matplotlib**.

## Stack

- `streamlit` — interactive web UI
- `scikit-learn` — KNN model, StandardScaler, metrics
- `matplotlib` — all graphs
- `pandas` — data tables
- `numpy` — numerical ops

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Pipeline

1. Load Iris Dataset (150 samples, 3 classes, 4 features)
2. Feature analysis (Sepal Length/Width, Petal Length/Width)
3. StandardScaler normalization (μ=0, σ=1)
4. Stratified shuffle-split (configurable test %)
5. KNN training (configurable K)
6. Evaluation — Confusion Matrix, F1, Precision, Recall

## Interactive Controls (Sidebar)

- **K Neighbors** — adjust K from 1 to 15
- **Test Size %** — control train/test ratio
- **Random Seed** — reproducibility
- **X/Y Axis Feature** — change the scatter plot axes

## Graphs

1. Confusion Matrix (heatmap)
2. Per-Class F1 Score (horizontal bar)
3. Feature Scatter Plot (interactive axes)
4. Class Distribution — Train vs Test
5. Accuracy vs K curve
6. Feature Std Before vs After Scaling
