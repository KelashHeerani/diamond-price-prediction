# 💎 Diamond Price Prediction

An end-to-end machine learning project that predicts the **price of a diamond** (USD) from its physical characteristics and quality grades. Gradient Boosting reaches **R² = 0.982** and a **mean absolute error of about $266** on held-out data.

## Dataset
- The classic *diamonds* dataset: **53,940 rows, 10 columns** (carat, cut, color, clarity, depth, table, x, y, z, price).
- The script downloads it once from the public `seaborn-data` repository and caches it locally in `data/diamonds.csv`.

## What the script does
1. **Cleans the data:** removes 146 duplicates, 19 rows with impossible zero dimensions and 3 outliers (53,772 rows remain).
2. **Explores it:** price distribution, price by cut/colour/clarity, correlation heatmap.
3. **Engineers features:** `volume` (x·y·z), recomputed depth %, and ordered encoding of cut, colour and clarity.
4. **Models log(price)** to handle skew; errors are reported back in dollars.
5. **Splits 80/20:** 43,017 train / 10,755 test rows.
6. **Compares models** with 5-fold cross-validation.
7. **Tunes** Gradient Boosting with `RandomizedSearchCV`.
8. **Evaluates once** on the held-out test set.
9. **Explains the model** with permutation importance.

## Results

| Model | CV R² | CV MAE (USD) |
|---|---|---|
| Linear Regression | 0.9556 | 444 |
| Random Forest | 0.9807 | 271 |
| Gradient Boosting | 0.9810 | 278 |

Tuned Gradient Boosting (learning rate 0.03, 600 iterations, 63 leaf nodes) on the test set:

| Metric | Score |
|---|---|
| R² | 0.9822 |
| MAE | $265.8 |
| RMSE | $526.6 |
| Median absolute % error | 4.54% |

> Random Forest had a slightly lower CV MAE, but Gradient Boosting had the best CV R² and was chosen for tuning. The tuned model cuts test MAE by about 40% versus the linear baseline ($440).

Most influential features: `y`, `carat`, `volume`, `clarity` (several are correlated size measurements, so importance is shared between them).

## Plots
`price_distribution.png`, `price_by_category.png`, `correlation_heatmap.png`, `predicted_vs_actual.png`, `feature_importance.png`

![Predicted vs actual](predicted_vs_actual.png)
![Feature importance](feature_importance.png)

## Project structure
```
.
├── diamond_price_prediction.py   # full pipeline
├── results.json                  # final metrics
├── requirements.txt
├── *.png                         # generated plots
└── README.md
```

## Run it
```bash
git clone https://github.com/KelashHeerani/diamond-price-prediction.git
cd diamond-price-prediction
pip install -r requirements.txt
python diamond_price_prediction.py
```

`requirements.txt`:
```
scikit-learn
pandas
numpy
matplotlib
seaborn
```

## Limitations
- Single historical snapshot with no dates, so price changes over time are not captured.
- Errors in dollars are larger for the most expensive diamonds.
- Learning project, not a pricing tool for real trading.

## Ideas to extend
- Compare XGBoost / LightGBM.
- Add SHAP values for per-prediction explanations.
- Save the model and serve it with FastAPI plus a small web form.

## Author
**Kelash Heerani** · [LinkedIn](https://www.linkedin.com/in/kelash-heerani-b8726a2b4)
