"""Model training."""

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression


def train(X: pd.DataFrame, y: pd.Series) -> LinearRegression:
    """Fit a linear regression model.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target vector.

    Returns
    -------
    LinearRegression
        Fitted model.
    """
    model = LinearRegression()
    model.fit(X, y)
    return model


def save_model(model: LinearRegression, path) -> None:
    """Persist a fitted model to disk using joblib.

    Parameters
    ----------
    model : LinearRegression
        Fitted model to save.
    path : str or Path
        Destination file path (e.g. models/linear_model.pkl).
    """
    joblib.dump(model, path)


if __name__ == "__main__":
    from claude_code_set_up_demo_00.config import MODELS_DIR, PROCESSED_DIR

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PROCESSED_DIR / "features.csv")
    X = df[["x0", "x1", "x2", "x3"]]
    y = df["y"]

    model = train(X, y)

    output_path = MODELS_DIR / "linear_model.pkl"
    save_model(model, output_path)

    coef_summary = dict(zip(X.columns, model.coef_.round(4)))
    print(f"Model trained → saved to {output_path}")
    print(f"  Intercept : {model.intercept_:.4f}  (true: 0.5)")
    print(f"  Coefs     : {coef_summary}  (true: x0=8.0, x1=-8.0, x2=0.5, x3=0.0)")
