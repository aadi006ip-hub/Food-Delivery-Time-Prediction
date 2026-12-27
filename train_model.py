"""Regenerate the deployment artifact using the notebook's tuned hyperparameters."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import sklearn
import xgboost
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from prediction import ROOT, MODEL_PATH, TARGET, FEATURES, clean_dataset, fit_fill_values, encode

PARAMS = dict(subsample=0.9, reg_lambda=2, reg_alpha=0, n_estimators=500,
              max_depth=8, learning_rate=0.01, colsample_bytree=1.0,
              random_state=42, n_jobs=2, tree_method="hist")


def train():
    data = clean_dataset()
    train, test = train_test_split(data, test_size=0.2, random_state=42)
    # Unlike the notebook, fit all data-dependent preprocessing exclusively on train.
    fill = fit_fill_values(train)
    x_train = encode(train, fill)
    x_test = encode(test, fill)
    scaler = StandardScaler()
    train_scaled = pd.DataFrame(scaler.fit_transform(x_train), columns=x_train.columns)
    test_scaled = pd.DataFrame(scaler.transform(x_test), columns=x_test.columns)
    model = XGBRegressor(**PARAMS)
    model.fit(train_scaled, train[TARGET])
    preds = model.predict(test_scaled)
    actual = test[TARGET].to_numpy()
    errors = abs(actual - preds)
    metadata = {
        "r2": float(r2_score(actual, preds)),
        "rmse": float(np.sqrt(mean_squared_error(actual, preds))),
        "mae": float(mean_absolute_error(actual, preds)),
        "train_r2": float(r2_score(train[TARGET], model.predict(train_scaled))),
        "orders": len(data), "train_rows": len(train), "test_rows": len(test),
        "distance_p95": float(train.distance_km.quantile(.95)),
        "error_p90": float(np.quantile(errors, .9)),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__, "joblib": joblib.__version__},
        "parameters": PARAMS,
    }
    # Reproducible, small sample for actual-vs-predicted chart; all metrics use full holdout.
    samples = pd.DataFrame({"Actual (min)": actual, "Predicted (min)": preds}).sample(600, random_state=42)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"schema_version": 1, "model": model, "scaler": scaler, "feature_names": list(x_train.columns),
                 "fill_values": fill, "metadata": metadata}, MODEL_PATH, compress=3)
    (MODEL_PATH.parent / "metrics.json").write_text(json.dumps(metadata, indent=2) + "\n")
    samples.to_csv(MODEL_PATH.parent / "holdout_sample.csv", index=False)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    train()
