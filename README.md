# claude-code-set-up-demo-00

## What this repo is

This project is a demonstration of [Claude Code](https://claude.ai/claude-code) — Anthropic's AI coding assistant — being asked to set up and build a basic machine learning project from a relatively minimal set of instructions.

The goal is not to showcase the linear regression model itself. The goal is to evaluate what an AI coding assistant does autonomously when given a domain-appropriate but loosely specified task:

- What does it get right out of the box?
- What does it assume without asking?
- What does it flag as a decision that requires human input?
- Where does it make technical mistakes?
- How does it handle ambiguity at the boundary between data science workflows and ML engineering workflows?

The full prompt history and a narrative account of key decisions is in [CONVERSATION.md](CONVERSATION.md).

---

## What the project does

A simple end-to-end ML pipeline built around a synthetic linear regression problem with engineered features:

**Data-generating process:**
```
Y = 0.5 + 2.0·4x(1−x) + 0.5·sin(2π·5·x) + Gamma(shape=2, scale=0.05)
```

The signal combines a quadratic arch, 5 cycles of sine oscillation, and asymmetric positive noise. The feature engineering step demonstrates how to *discover* the sine period from data using FFT residual analysis, rather than assuming it is known.

The pipeline also demonstrates batch inference: 5 small batches of new observations arrive as CSVs and are processed through the same feature engineering and prediction steps.

---

## Project structure

```
├── data/
│   ├── external/       ← incoming inference batches (batch_01.csv … batch_05.csv)
│   ├── interim/        ← intermediate data (unused in this pipeline)
│   ├── processed/
│   │   ├── features.csv
│   │   └── predictions/
│   │       ├── train_predictions.csv
│   │       └── batch_01_predictions.csv … batch_05_predictions.csv
│   └── raw/            ← raw.csv (200 training observations)
├── models/
│   └── linear_model.pkl
├── notebooks/
│   ├── 000_01_inspect-raw-data.ipynb
│   ├── 001_01_feature-engineering-fft.ipynb
│   ├── 002_01_model-evaluation.ipynb
│   └── 002_02_inspect-batch-predictions.ipynb
├── claude_code_set_up_demo_00/          ← source module
│   ├── config.py            ← paths and pipeline constants
│   ├── dataset.py           ← data generation, ingestion, and QA
│   ├── features.py          ← feature engineering
│   ├── plots.py             ← plot utilities
│   └── modeling/
│       ├── train.py         ← model training
│       ├── predict.py       ← training-set predictions
│       └── batch_predict.py ← batch inference
├── CLAUDE.md           ← project-level instructions for Claude Code
├── CONVERSATION.md     ← prompt history and decision narrative
├── environment.yml
├── Makefile
└── pyproject.toml
```

---

## A note on data files

In a production project, all data and model files would be excluded from version control via `.gitignore`. The standard pattern would be:

```
data/raw/*
data/interim/*
data/processed/*
data/external/*
models/*
!data/**/.gitkeep
!models/.gitkeep
```

This repo intentionally includes all data and model outputs. The entire repo is under 1 MB and keeping the outputs in place lets readers browse the pipeline results without needing to clone and run anything.

---

## Pipeline

The `.py` modules are the pipeline. Notebooks are inspection tools only — they read outputs written by the pipeline scripts and are not part of the execution chain.

```
make data            # generate raw.csv + batch_01.csv … batch_05.csv
make features        # engineer features → features.csv
make train           # fit model → linear_model.pkl
make predict         # training predictions → predictions/train_predictions.csv
make predict-batches # batch inference → predictions/batch_NN_predictions.csv

make all             # runs data → features → train → predict in one step
```

---

## Setup

```bash
conda env create -f environment.yml
conda activate claude-code-set-up-demo-00
pip install -e .
```

Then run `make all && make predict-batches`, and open the notebooks with the `claude-code-set-up-demo-00` kernel.

---

## Author

Mainly just Claude Code, with Glen riding side-car and pointing at the scenery... checking the map... etc.
