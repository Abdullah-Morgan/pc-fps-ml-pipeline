# PC Gaming FPS Predictor — scikit-learn ML Pipeline

An end-to-end `scikit-learn` machine learning pipeline that predicts PC gaming performance (FPS) from CPU/GPU hardware specifications and game settings, tuned with 5-fold cross-validated `GridSearchCV` and deployed as a live Vercel web app.

## Dataset
* **Source:** OpenML `fps_benchmark` (ID: `44992`) — 24,624 benchmark records.
* **Split:** 80% Training (19,699 rows) / 20% Held-Out Test Set (4,925 rows).

## Pipeline & Results
* **Preprocessing (`ColumnTransformer`):**
  * Numerical specs (11 features): `SimpleImputer(strategy="median")` + `StandardScaler`
  * Categorical settings (3 features): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`
* **Model & Tuning:** `RandomForestRegressor` tuned via 5-fold `GridSearchCV` (8 hyperparameter combinations, 40 fits).
* **Best Hyperparameters:** `n_estimators=100`, `max_depth=18`, `min_samples_leaf=2`
* **Held-Out Test Evaluation:**
  * **Random Forest Pipeline:** $R^2 = 0.9691$ | MAE = `7.01 FPS` | RMSE = `9.47 FPS`
  * **Ridge Linear Baseline:** $R^2 = 0.9250$ | MAE = `10.94 FPS` | RMSE = `14.76 FPS`

## Run Locally
```bash
pip install -r requirements.txt
python train.py
```