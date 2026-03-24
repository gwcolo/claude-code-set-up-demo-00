"""Project-wide configuration: paths and constants."""

from pathlib import Path

# Repository root (one level up from this file)
ROOT_DIR = Path(__file__).resolve().parents[1]

# Data directories
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"

# Output directories
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Data generation parameters
N_SAMPLES = 200
RANDOM_SEED = 42

# Sine frequency (cycles over x ∈ [0, 1]) — discovered via FFT analysis.
# See notebooks/001_01_feature-engineering-fft.ipynb for the discovery workflow.
SINE_CYCLES = 5
