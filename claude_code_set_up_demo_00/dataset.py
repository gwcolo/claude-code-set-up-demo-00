"""Data ingestion, generation, and QA for raw inputs."""

import numpy as np
import pandas as pd


def generate_data(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic regression data.

    Data-generating process:
        Y = 0.5 + 2.0 * 4x(1-x) + 0.5 * sin(2π * 5 * x) + Gamma(shape=2, scale=0.05)

    The quadratic term peaks at ~2.0 when x=0.5 and is ~0 at the boundaries.
    The sine term adds 5 full cycles of oscillation with amplitude ±0.5.
    The baseline offset of 0.5 ensures Y > 0 everywhere before noise is added.
    Gamma noise is strictly positive and asymmetric (mean ≈ 0.1).

    Parameters
    ----------
    n : int
        Number of observations. Default 200.
    seed : int
        Random seed for reproducibility. Default 42.

    Returns
    -------
    pd.DataFrame
        Columns: x0 (float, evenly spaced on [0, 1]), y (float, target).
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)

    quadratic = 2.0 * 4 * x * (1 - x)          # peaks at 2.0 when x=0.5
    sine = 0.5 * np.sin(2 * np.pi * 5 * x)      # ±0.5, 5 cycles
    noise = rng.gamma(shape=2, scale=0.05, size=n)  # strictly positive, mean≈0.1

    y = 0.5 + quadratic + sine + noise

    return pd.DataFrame({"x0": x, "y": y})


def load_raw(path) -> pd.DataFrame:
    """Load raw data from a CSV file.

    Parameters
    ----------
    path : str or Path
        Path to the raw CSV file.

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    FileNotFoundError
        If the file does not exist at the given path.
    ValueError
        If the file is empty or cannot be parsed as a DataFrame.
    """
    path = str(path)
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Raw data file not found: {path}")
    except Exception as e:
        raise ValueError(f"Could not parse file as CSV: {path}\n{e}")

    if df.empty:
        raise ValueError(f"Raw data file is empty: {path}")

    return df


def validate_schema(df: pd.DataFrame, required_columns: list[str]) -> None:
    """Check that all required columns are present in the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    required_columns : list of str
        Column names that must be present.

    Raises
    ------
    ValueError
        If any required columns are missing.
    """
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def validate_no_nulls(df: pd.DataFrame, columns: list[str]) -> None:
    """Check that specified columns contain no null values.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    columns : list of str
        Columns to check for nulls.

    Raises
    ------
    ValueError
        If any nulls are found, with a count per column.
    """
    null_counts = {col: int(df[col].isna().sum()) for col in columns if col in df.columns}
    nulls_found = {col: count for col, count in null_counts.items() if count > 0}
    if nulls_found:
        raise ValueError(f"Null values found: {nulls_found}")


def generate_batch_data(
    n_batches: int = 5,
    batch_size: int = 25,
    base_seed: int = 100,
) -> list[pd.DataFrame]:
    """Generate synthetic batch data simulating incoming inference observations.

    Each batch contains randomly sampled x0 values (not evenly spaced) with
    x0 quantized to 2 decimal places and y quantized to 1 decimal place, giving
    the data a realistic "measured instrument" appearance.

    Parameters
    ----------
    n_batches : int
        Number of batches to generate. Default 5.
    batch_size : int
        Observations per batch. Default 25.
    base_seed : int
        Base random seed; each batch uses base_seed + batch_index for independence.

    Returns
    -------
    list of pd.DataFrame
        Each DataFrame has columns x0 (float, 2 d.p.) and y (float, 1 d.p.).
    """
    batches = []
    for i in range(n_batches):
        rng = np.random.default_rng(base_seed + i)
        x = np.round(rng.uniform(0, 1, size=batch_size), 2)

        quadratic = 2.0 * 4 * x * (1 - x)
        sine = 0.5 * np.sin(2 * np.pi * 5 * x)
        noise = rng.gamma(shape=2, scale=0.05, size=batch_size)
        y = np.round(0.5 + quadratic + sine + noise, 1)

        batches.append(pd.DataFrame({"x0": x, "y": y}))
    return batches


if __name__ == "__main__":
    from claude_code_set_up_demo_00.config import EXTERNAL_DIR, N_SAMPLES, RANDOM_SEED, RAW_DIR

    # --- Training data ---
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RAW_DIR / "raw.csv"

    df = generate_data(n=N_SAMPLES, seed=RANDOM_SEED)
    validate_schema(df, required_columns=["x0", "y"])
    validate_no_nulls(df, columns=["x0", "y"])

    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} rows → saved to {output_path}")

    # --- Inference batches ---
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    batches = generate_batch_data(n_batches=5, batch_size=25)

    for i, batch in enumerate(batches, start=1):
        batch_path = EXTERNAL_DIR / f"batch_{i:02d}.csv"
        batch.to_csv(batch_path, index=False)
        print(f"Generated batch {i:02d} ({len(batch)} rows) → saved to {batch_path}")
