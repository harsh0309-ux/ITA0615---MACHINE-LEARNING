
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def train_prediction_model(df, target):

    if target not in ["u", "v", "pressure"]:
        raise ValueError("Invalid prediction target.")

    if len(df) < 10:
        raise ValueError(
            "At least 10 data points are required for model training."
        )

    X = df[["x", "y"]]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    return {
        "model": model,
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "actual": y_test.to_numpy(),
        "predicted": predictions
    }
