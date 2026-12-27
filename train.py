import json
import os
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CPU_NUM_COLS = [
    "CpuNumberOfCores",
    "CpuNumberOfThreads",
    "CpuBaseClock",
    "CpuTurboClock",
    "CpuCacheL3",
]

GPU_NUM_COLS = [
    "GpuMemorySize",
    "GpuMemoryBus",
    "GpuBandwidth",
    "GpuBoostClock",
    "GpuFP32Performance",
]

NUMERICAL_FEATURES = CPU_NUM_COLS + GPU_NUM_COLS + ["GameResolution"]
CATEGORICAL_FEATURES = ["GameName", "GameSetting", "GpuMemoryType"]
TARGET = "FPS"


def make_preprocessor():
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUMERICAL_FEATURES),
        ("cat", cat_pipe, CATEGORICAL_FEATURES),
    ])


def clean_feature_name(raw_name):
    return raw_name.replace("num__", "").replace("cat__", "")


def main():
    # 1. Load dataset (cache locally so we only download once)
    if os.path.exists("fps_data.csv"):
        print("1. Loading cached fps_data.csv...")
        df = pd.read_csv("fps_data.csv")
    else:
        print("1. Downloading fps_benchmark from OpenML (saves fps_data.csv)...")
        data = fetch_openml(data_id=44992, as_frame=True, parser="auto")
        df = data.frame
        df.to_csv("fps_data.csv", index=False)

    raw_rows = len(df)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET]).copy()
    df = df[df[TARGET] > 0].copy()

    for col in NUMERICAL_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Convert categoricals to object so missing values stay NaN for SimpleImputer
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("object")

    print(f"   Rows: {raw_rows} raw -> {len(df)} valid")

    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    # 2. Held-out 80/20 split (test set is locked away until final evaluation)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"2. Split: {len(X_train)} train / {len(X_test)} held-out test")

    # 3. Quick linear baseline (Ridge) to compare against Random Forest
    print("3. Training Ridge baseline pipeline...")
    baseline_pipe = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("model", Ridge(alpha=1.0)),
    ])
    baseline_pipe.fit(X_train, y_train)
    base_preds = baseline_pipe.predict(X_test)
    base_r2 = float(r2_score(y_test, base_preds))
    base_mae = float(mean_absolute_error(y_test, base_preds))
    base_rmse = float(root_mean_squared_error(y_test, base_preds))
    print(f"   Baseline Ridge -> R2: {base_r2:.4f} | MAE: {base_mae:.2f} FPS | RMSE: {base_rmse:.2f} FPS")

    # 4. Main ML Pipeline + 5-fold Cross-Validated GridSearchCV
    print("4. Running 5-fold GridSearchCV on RandomForestRegressor (8 combos = 40 fits)...")
    rf_pipe = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("model", RandomForestRegressor(random_state=42, max_features=0.6)),
    ])

    param_grid = {
        "model__n_estimators": [60, 100],
        "model__max_depth": [12, 18],
        "model__min_samples_leaf": [2, 5],
    }

    grid = GridSearchCV(
        rf_pipe,
        param_grid=param_grid,
        cv=5,
        scoring="r2",
        n_jobs=-1,
        verbose=1,
    )
    grid.fit(X_train, y_train)

    best_pipe = grid.best_estimator_
    best_params = {k.replace("model__", ""): v for k, v in grid.best_params_.items()}
    best_cv_r2 = float(grid.best_score_)

    # 5. Final evaluation on held-out test set
    test_preds = best_pipe.predict(X_test)
    test_r2 = float(r2_score(y_test, test_preds))
    test_mae = float(mean_absolute_error(y_test, test_preds))
    test_rmse = float(root_mean_squared_error(y_test, test_preds))

    print("\n=== HELD-OUT TEST SET RESULTS ===")
    print(f"Best Hyperparameters: {best_params}")
    print(f"Best 5-Fold CV R2:    {best_cv_r2:.4f}")
    print(f"Test R2 Score:        {test_r2:.4f}")
    print(f"Test MAE:             {test_mae:.2f} FPS")
    print(f"Test RMSE:            {test_rmse:.2f} FPS")

    # 6. Save compressed model pipeline
    joblib.dump(best_pipe, "model.joblib", compress=3)
    model_size_mb = os.path.getsize("model.joblib") / (1024 * 1024)
    print(f"\nSaved model.joblib ({model_size_mb:.2f} MB)")

    # 7. Extract CV table, feature importances, and sample predictions for the web UI
    cv_df = pd.DataFrame(grid.cv_results_).sort_values("rank_test_score")
    cv_results = [
        {
            "n_estimators": int(row["param_model__n_estimators"]),
            "max_depth": int(row["param_model__max_depth"]),
            "min_samples_leaf": int(row["param_model__min_samples_leaf"]),
            "mean_cv_r2": round(float(row["mean_test_score"]), 4),
            "std_cv_r2": round(float(row["std_test_score"]), 4),
        }
        for _, row in cv_df.iterrows()
    ]

    raw_feat_names = best_pipe.named_steps["preprocessor"].get_feature_names_out()
    importances = best_pipe.named_steps["model"].feature_importances_
    feat_pairs = sorted(
        [(clean_feature_name(n), float(imp)) for n, imp in zip(raw_feat_names, importances)],
        key=lambda x: x[1],
        reverse=True,
    )
    top_features = [
        {"feature": name, "importance": round(imp * 100, 2)}
        for name, imp in feat_pairs[:12]
    ]

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(y_test), size=min(80, len(y_test)), replace=False)
    sample_predictions = [
        {
            "actual": round(float(y_test.iloc[i]), 1),
            "predicted": round(float(test_preds[i]), 1),
        }
        for i in sample_idx
    ]

    # 8. Build safe defaults & real CPU/GPU presets for the web form
    global_medians = {
        col: float(df[col].median()) for col in NUMERICAL_FEATURES
    }
    numeric_ranges = {
        col: {
            "min": round(float(df[col].min()), 2),
            "median": round(global_medians[col], 2),
            "max": round(float(df[col].max()), 2),
        }
        for col in NUMERICAL_FEATURES
    }
    global_mem_mode = str(df["GpuMemoryType"].dropna().mode().iloc[0])

    cpus = {}
    for name, grp in df.dropna(subset=["CpuName"]).groupby("CpuName", observed=True):
        entry = {}
        for col in CPU_NUM_COLS:
            val = grp[col].median()
            entry[col] = round(float(global_medians[col] if pd.isna(val) else val), 2)
        cpus[str(name)] = entry

    gpus = {}
    for name, grp in df.dropna(subset=["GpuName"]).groupby("GpuName", observed=True):
        entry = {}
        for col in GPU_NUM_COLS:
            val = grp[col].median()
            entry[col] = round(float(global_medians[col] if pd.isna(val) else val), 2)
        mem_modes = grp["GpuMemoryType"].dropna().mode()
        entry["GpuMemoryType"] = str(mem_modes.iloc[0]) if not mem_modes.empty else global_mem_mode
        gpus[str(name)] = entry

    games = sorted(df["GameName"].dropna().astype(str).unique().tolist())
    settings = sorted(df["GameSetting"].dropna().astype(str).unique().tolist())
    resolutions = sorted(int(r) for r in df["GameResolution"].dropna().unique().tolist())
    memory_types = sorted(df["GpuMemoryType"].dropna().astype(str).unique().tolist())

    metadata = {
        "metrics": {
            "test_r2": round(test_r2, 4),
            "test_mae": round(test_mae, 2),
            "test_rmse": round(test_rmse, 2),
            "best_cv_r2": round(best_cv_r2, 4),
            "baseline_r2": round(base_r2, 4),
            "baseline_mae": round(base_mae, 2),
            "baseline_rmse": round(base_rmse, 2),
            "best_params": best_params,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "total_rows": int(len(df)),
        },
        "cv_results": cv_results,
        "top_features": top_features,
        "sample_predictions": sample_predictions,
        "options": {
            "games": games,
            "settings": settings,
            "resolutions": resolutions,
            "memory_types": memory_types,
        },
        "numeric_ranges": numeric_ranges,
        "cpus": dict(sorted(cpus.items())),
        "gpus": dict(sorted(gpus.items())),
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }

    with open("metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Saved metadata.json")
    print(f"Presets: {len(cpus)} CPUs | {len(gpus)} GPUs | {len(games)} Games | Resolutions: {resolutions}")
    print(f"Settings: {settings}")
    print("\nSample row (to confirm units):")
    print(df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES + [TARGET]].iloc[0].to_dict())
    print("\nVersions:", metadata["versions"])


if __name__ == "__main__":
    main()