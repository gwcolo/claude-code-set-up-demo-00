"""Model prediction."""

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression


def load_model(path) -> LinearRegression:
    """Load a fitted model from disk.

    Parameters
    ----------
    path : str or Path
        Path to a joblib-serialised model file.

    Returns
    -------
    LinearRegression
        Fitted model.
    """
    return joblib.load(path)


def predict(model: LinearRegression, X: pd.DataFrame) -> pd.Series:
    """Generate predictions from a fitted model.

    Parameters
    ----------
    model : LinearRegression
        Fitted model.
    X : pd.DataFrame
        Feature matrix.

    Returns
    -------
    pd.Series
        Predicted values, indexed to match X.
    """
    return pd.Series(model.predict(X), index=X.index, name="y_pred")


if __name__ == "__main__":
    from claude_code_set_up_demo_00.config import MODELS_DIR, PROCESSED_DIR

    df = pd.read_csv(PROCESSED_DIR / "features.csv")
    X = df[["x0", "x1", "x2", "x3"]]

    model = load_model(MODELS_DIR / "linear_model.pkl")
    df["y_pred"] = predict(model, X)

    predictions_dir = PROCESSED_DIR / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    output_path = predictions_dir / "train_predictions.csv"
    df.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")
