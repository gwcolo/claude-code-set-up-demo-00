"""Batch inference: run predictions on all CSVs in data/external/."""

import pandas as pd

from claude_code_set_up_demo_00.dataset import load_raw, validate_no_nulls, validate_schema
from claude_code_set_up_demo_00.features import build_features
from claude_code_set_up_demo_00.modeling.predict import load_model, predict


def run_batch_inference(external_dir, predictions_dir, model_path, sine_cycles: int) -> None:
    """Process all batch CSVs in external_dir and write predictions to predictions_dir.

    For each batch_XX.csv found in external_dir:
        1. Load and validate (schema + nulls)
        2. Engineer features using the same SINE_CYCLES as training
        3. Predict with the saved model
        4. Save x0, engineered features, y (observed), y_pred to predictions_dir

    Parameters
    ----------
    external_dir : Path
        Directory containing incoming batch CSVs (batch_01.csv, batch_02.csv, ...).
    predictions_dir : Path
        Directory where prediction CSVs will be written.
    model_path : Path
        Path to the saved joblib model file.
    sine_cycles : int
        Sine frequency used during training — must match training feature engineering.
    """
    predictions_dir.mkdir(parents=True, exist_ok=True)

    batch_files = sorted(external_dir.glob("batch_*.csv"))
    if not batch_files:
        print(f"No batch files found in {external_dir}")
        return

    model = load_model(model_path)

    for batch_path in batch_files:
        df = load_raw(batch_path)
        validate_schema(df, required_columns=["x0"])
        validate_no_nulls(df, columns=["x0"])

        features = build_features(df, sine_cycles=sine_cycles)
        features["y_pred"] = predict(model, features[["x0", "x1", "x2", "x3"]])

        output_path = predictions_dir / f"{batch_path.stem}_predictions.csv"
        features.to_csv(output_path, index=False)
        print(f"  {batch_path.name} → {output_path.name}  ({len(features)} rows)")


if __name__ == "__main__":
    from claude_code_set_up_demo_00.config import EXTERNAL_DIR, MODELS_DIR, PROCESSED_DIR, SINE_CYCLES

    print("Running batch inference...")
    run_batch_inference(
        external_dir=EXTERNAL_DIR,
        predictions_dir=PROCESSED_DIR / "predictions",
        model_path=MODELS_DIR / "linear_model.pkl",
        sine_cycles=SINE_CYCLES,
    )
    print("Done.")
