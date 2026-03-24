"""Feature engineering: transforms raw data into model-ready features."""

import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame, sine_cycles: int) -> pd.DataFrame:
    """Add engineered features to the raw DataFrame.

    Features added:
        x1 = x0²                            captures the quadratic trend
        x2 = sin(2π * sine_cycles * x0)     captures the periodic signal (sine phase)
        x3 = cos(2π * sine_cycles * x0)     captures the periodic signal (cosine phase)

    Both x2 and x3 are included so the model can fit any phase offset without
    assuming the signal peaks at a fixed point.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain column 'x0'.
    sine_cycles : int
        Number of full sine cycles over x ∈ [0, 1]. Determined via FFT analysis
        of polynomial-fit residuals — see notebooks/001_01_feature-engineering-fft.ipynb.

    Returns
    -------
    pd.DataFrame
        Columns: x0, x1, x2, x3, y (y passed through unchanged).

    Raises
    ------
    ValueError
        If 'x0' is not present in df.
    """
    if "x0" not in df.columns:
        raise ValueError("Input DataFrame must contain column 'x0'.")

    out = df.copy()
    out["x1"] = out["x0"] ** 2
    out["x2"] = np.sin(2 * np.pi * sine_cycles * out["x0"])
    out["x3"] = np.cos(2 * np.pi * sine_cycles * out["x0"])

    cols = ["x0", "x1", "x2", "x3", "y"] if "y" in out.columns else ["x0", "x1", "x2", "x3"]
    return out[cols]


if __name__ == "__main__":
    from claude_code_set_up_demo_00.config import PROCESSED_DIR, RAW_DIR, SINE_CYCLES
    from claude_code_set_up_demo_00.dataset import load_raw, validate_no_nulls, validate_schema

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw(RAW_DIR / "raw.csv")
    validate_schema(df, required_columns=["x0", "y"])
    validate_no_nulls(df, columns=["x0", "y"])

    features = build_features(df, sine_cycles=SINE_CYCLES)

    output_path = PROCESSED_DIR / "features.csv"
    features.to_csv(output_path, index=False)
    print(f"Built features {list(features.columns)} for {len(features)} rows → saved to {output_path}")
