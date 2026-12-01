"""Model comparison, diagnostics and surrogate-field prediction."""

import io
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["x", "y"]
TARGETS = ["u", "v", "pressure", "velocity"]
GP_MAX_POINTS = 1500  # GP training is O(n^3)


def build_model(name: str, params: dict | None = None):
    p = params or {}
    if name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=p.get("n_estimators", 200),
            max_depth=p.get("max_depth"),
            random_state=42,
            n_jobs=-1,
        )
    if name == "Gradient Boosting":
        return GradientBoostingRegressor(
            n_estimators=p.get("n_estimators", 200),
            max_depth=p.get("max_depth") or 3,
            learning_rate=p.get("learning_rate", 0.1),
            random_state=42,
        )
    if name == "K-Nearest Neighbors":
        return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=p.get("n_neighbors", 5), weights="distance"))
    if name == "Neural Network (MLP)":
        return make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=p.get("max_iter", 1000), early_stopping=True, random_state=42),
        )
    if name == "Gaussian Process":
        kernel = ConstantKernel() * RBF(length_scale=[1.0, 1.0]) + WhiteKernel(1e-4)
        return make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=42))
    raise ValueError(f"Unknown model: {name}")


MODEL_NAMES = ["Random Forest", "Gradient Boosting", "K-Nearest Neighbors", "Neural Network (MLP)", "Gaussian Process"]


def _training_frame(df, name):
    if name == "Gaussian Process" and len(df) > GP_MAX_POINTS:
        return df.sample(GP_MAX_POINTS, random_state=42)
    return df


def compare_models(df: pd.DataFrame, target: str, model_names, params=None, test_size=0.2, cv_folds=5) -> dict:
    """Train each model on a shared split; return leaderboard and fitted models."""
    if target not in TARGETS:
        raise ValueError(f"Invalid target '{target}'.")
    if len(df) < 20:
        raise ValueError("At least 20 data points are required for model comparison.")

    train_df, test_df = train_test_split(df, test_size=test_size, random_state=42)
    X_test, y_test = test_df[FEATURES], test_df[target]

    rows, fitted = [], {}
    for name in model_names:
        sub = _training_frame(train_df, name)
        X_train, y_train = sub[FEATURES], sub[target]
        model = build_model(name, params)

        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - start
        pred = model.predict(X_test)

        cv_r2 = np.nan
        if cv_folds and cv_folds > 1 and name != "Gaussian Process":
            cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
            cv_r2 = float(np.mean(cross_val_score(build_model(name, params), X_train, y_train, cv=cv, scoring="r2")))

        rows.append({
            "Model": name,
            "R²": r2_score(y_test, pred),
            "CV R²": cv_r2,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
            "Train time (s)": fit_time,
            "Train points": len(sub),
        })
        fitted[name] = {"model": model, "predicted": pred}

    board = pd.DataFrame(rows).sort_values("R²", ascending=False).reset_index(drop=True)
    return {
        "leaderboard": board,
        "best": board.loc[0, "Model"],
        "models": fitted,
        "test": test_df.reset_index(drop=True),
        "target": target,
    }


def feature_importance(model, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    result = permutation_importance(model, X, y, n_repeats=10, random_state=42)
    return pd.DataFrame({
        "feature": X.columns,
        "importance": result.importances_mean,
        "std": result.importances_std,
    }).sort_values("importance", ascending=False)


def predict_grid(model, df: pd.DataFrame, resolution: int = 80):
    gx = np.linspace(df["x"].min(), df["x"].max(), resolution)
    gy = np.linspace(df["y"].min(), df["y"].max(), resolution)
    X, Y = np.meshgrid(gx, gy)
    Z = model.predict(pd.DataFrame({"x": X.ravel(), "y": Y.ravel()})).reshape(X.shape)
    return gx, gy, Z


def predict_point(model, x: float, y: float) -> float:
    return float(model.predict(pd.DataFrame({"x": [x], "y": [y]}))[0])


def export_model(model, target: str, model_name: str) -> bytes:
    buffer = io.BytesIO()
    joblib.dump({"model": model, "target": target, "name": model_name, "features": FEATURES}, buffer)
    return buffer.getvalue()


def load_model(file) -> dict:
    bundle = joblib.load(file)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError("File is not a model exported by this platform.")
    return bundle
