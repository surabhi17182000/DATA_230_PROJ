# DATA230 Final Project: SF Rent Board Housing Inventory (FINAL)

One pipeline, one dataset, one model. The slides, the report, the Plotly Dash app and the Streamlit app all
read the files this folder produces, so every number in the presentation comes from the same run.

## Run order (do this once, in this folder)

| Step | File | Time | Creates |
|---|---|---|---|
| 0 | Keep `Rent_Board_Housing_Inventory_20261006.csv` (the original download) in this folder or one folder up | | |
| 1 | `Rent_EDA_Final.ipynb` | ~1–2 min | `rent_model_ready.csv`, `rent_dashboard_data.csv`, `eda_decision_table.csv`, `model_feature_table.csv` |
| 2 | `Rent_ML_Models.ipynb` | ~45–50 min | `rent_features.py`, `rent_model_*.joblib`, `model_card.json`, `ml_*.csv`, `neighborhood_profiles.csv`, `typical_unit_by_bedrooms.csv` |
| 3 | `streamlit run streamlit_app.py` | | Rent Estimator (http://localhost:8501) |
| 4 | `python dash_app.py` | | Market Explorer (http://127.0.0.1:8050) |

Install first: `pip install -r requirements.txt`. Run steps 2–4 in the same Python environment: the saved models
only load with the scikit-learn and LightGBM versions that created them.

After step 2, use **only** the numbers in `model_card.json` and `ml_metrics.csv` in the slides and report.

## The source file matters

Use the original CSV from data.sf.gov (dataset gdc7-dmcn). An earlier copy had been re-saved in Excel: its 19-digit
`unique_id` values were rounded (278,275 distinct IDs for 551,551 rows), which created 39 false "exact duplicates" and a
wrong finding ("up to 104 units share one ID"). The original has 551,551 unique IDs and **no** exact duplicates.
The EDA notebook now stops with a clear message if it is given a damaged file.

Effect on results: the final analysis set has the same 478,782 rows; 969 rows (0.2%) differ, from the one-day-newer
download, not from cleaning. Expect the model metrics to move by a dollar or two at most.

## Final decisions: what we kept from each version

| Topic | Final choice | Source | Why |
|---|---|---|---|
| Source file | Original download, 20261006 | Ours | Excel-damaged IDs in the other copy |
| ID check | `unique_id` read as text; checked unique, then dropped | Both (fixed) | Proves no exact duplicates; carries no rent information |
| Rows identical apart from ID (~40,800) | Kept as separate units | Both | Same building, masked addresses, no unit number |
| Analysis population | Tenant-occupied units with a rent > $0 | Sudeshna | Rent is collected only on the tenant form; vacant-unit "rents" are undocumented; $0 is not a price |
| Rent target | $250-band midpoint; $7000+ = 7,000 (ceiling, flagged) | Both | Same rule in both |
| Bedrooms / bathrooms | Labels standardized; unreadable codes dropped (~0.35%); Shared = 0 private baths | Sudeshna | Ordered numbers work for every model |
| Square footage / property age | Missing values imputed inside the pipeline, after the split | Both | No leakage from test data |
| **tenancy_years** | Submission year minus move-in year; impossible dates removed; ranged "Year Unknown" labels converted and flagged | Sudeshna | Strongest driver of rent; built without rent, so no leakage |
| Rent over time | Shown with the sample-mix caveat (small buildings joined in 2023) | Sudeshna | Raw trend mixes rent growth with who reported |
| Split | 80/20, grouped by block, balanced by building size, with grouped 5-fold CV on the 80% | Sudeshna | See below |
| Baselines | Overall median, bedroom median, neighborhood × bedroom median | Both | The bedroom baseline we proposed is now the main comparison |
| Models | Baselines, Linear Regression, Random Forest, LightGBM (final) | Sudeshna | LightGBM best on cross-validation |
| Explainability | Permutation importance (single and grouped), SHAP summary, dependence and waterfalls | Both | Rubric: feature importance + explainability |
| Prediction range | 80% range from quantile models, calibrated on a held-out fold (not the test set) | Sudeshna | Test coverage 79.8% |
| Time check | Model trained on 2022–2025, tested on 2026 | Sudeshna | Shows it still works one year ahead |

## Retired (do not use in slides or demos)

- Our `train_models.py`, `app.py`, `ml_artifacts/`, `ml_figures/` and `SF_Rent_Board_ML_Results.pptx`: older XGBoost
  model without tenancy (R² 0.64). Superseded.
- Any copy of the raw CSV re-saved in Excel, and any model files made from it.
- EDA slides built from the November portal download (562,491 rows): rebuild from this folder's outputs.

## 60/20/20 or 80/20: which split?

Both are valid, and both are grouped by block. **We use 80/20 with grouped 5-fold cross-validation.**

- **More training data.** Models train on 80% of the units instead of 60%.
- **More reliable model choice.** With cross-validation every training unit is used for validation once, so each
  model's score is an average of 5 results with a spread (for example CV MAE $424 ± $7). A single 20% validation set
  gives one number with no spread, and a lucky or unlucky split can pick the wrong model.
- **The test set is still untouched.** It is used once, at the end, exactly as Lecture 12 requires.

A three-way 60/20/20 split is the better choice when retraining is too slow for cross-validation, or for early
stopping on neural networks. Neither applies here.

## Dashboards

| | Streamlit: Rent Estimator | Plotly Dash: Market Explorer |
|---|---|---|
| Question | What should this unit rent for, and why? | Where and how do rents differ, and where is the model right or wrong? |
| ML shown | Prediction with 80% range, new-lease vs current-tenant mode, SHAP waterfall, comparable units, model accuracy, drivers, what-if cases | Model comparison, predicted vs actual, grouped importance, accuracy by neighborhood, current vs new-lease gap |

Both read the same files. In the live demo, show model accuracy in one app only, so the two demos do not repeat.
