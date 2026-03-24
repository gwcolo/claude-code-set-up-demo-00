# Claude Code Conversation Log

This document summarises the prompts and key decision points from the Claude Code session that produced this repository. It is written for readers who want to understand *what human guidance went in* and *what Claude decided on its own*.

---

## Who is Glen?

Glen is a PhD data scientist and statistician working in life sciences and biotech consulting. His work regularly straddles two worlds that have different norms around code structure and tooling:

- **Data science / statistics work**: exploratory, hypothesis-driven, notebook-heavy. Researchers and clients are comfortable with Jupyter. The "output" is often a report or a chart, not a deployed artefact.
- **Machine learning / engineering work**: modular `.py` code, reproducible pipelines, serialised models, scripts that can be scheduled or run in CI. The notebook is an inspection tool, not the destination.

This tension — when to use notebooks and when to use scripts, and how to structure a project that might need to be handed off or maintained — is one of the things Glen wanted to probe with this demo.

Glen uses Cookiecutter Data Science v2 (CCDS v2) as his standard project template and conda for environment management. Both of these are specified in his global Claude Code instructions (`~/.claude/CLAUDE.md`), which also instruct Claude to ask two questions at the start of every new project session before doing anything else.

---

## The global instructions that shaped this project

Glen's global `CLAUDE.md` file contains several directives that directly influenced how Claude behaved here. The most relevant:

**Session-start questions (mandatory before any work begins):**
1. Is this an *analysis project* or an *ML engineering project*?
   - Analysis → notebooks are the destination; the source module will mostly be empty
   - ML engineering → `.py` modules are the destination; notebooks are the inspection harness
2. How much defensive coding, error handling, and abstraction does this project require?

These questions are required because the answer changes almost every structural decision — what goes in `.py` files, how much scaffolding to add, whether to write unit tests, etc. Claude is explicitly told never to infer the answers from the project name or directory structure.

**Code proportionality:** Claude is instructed to write code proportionate to task complexity — no defensive checks, helpers, or abstractions beyond what the data complexity warrants unless asked.

**CCDS v2 as the default template:** All new projects use Cookiecutter Data Science v2 as the directory template. Module naming follows a specific convention (project directory name, hyphens to underscores, numeric prefix stripped).

---

## The prompts, in order

### 1. "What are my default instructions for setting up a new project folder?"

Glen started by asking Claude to summarise its own instructions for project setup. This is a meta-question — Glen was checking that Claude had absorbed the global `CLAUDE.md` correctly before proceeding.

Claude correctly summarised: CCDS v2 template, conda environment, the two mandatory session-start questions, and the notebook/script naming conventions.

---

### 2. "Please set up the folder structure for this project."

Before touching a single file, Claude asked the two mandatory session-start questions and one clarification (whether the directory name had a numeric prefix to strip).

**Glen's answers:**
- Project mode: **ML engineering**
- Code specs: **Moderate. Particularly for data pipelines and QA at data ingestion.**
- Numeric prefix: **No.**

Module name therefore: `claude_code_set_up_demo_00`.

Claude then created the full CCDS v2 directory tree, `environment.yml`, `pyproject.toml`, a project-level `CLAUDE.md` (recording mode and code specs for future sessions), `.gitignore`, and stub `.py` files for each module with docstrings.

**One immediate bug:** `pyproject.toml` used `setuptools.backends.legacy:build` as the build backend — a non-standard path that caused `conda env create` to fail. Glen pasted the error and Claude corrected it to the standard `setuptools.build_meta`. This was a straightforward hallucination of a non-existent setuptools API path.

---

### 3. "What is the relationship between notebooks and .py files?"

Glen noticed that Claude's description of the project made notebooks sound like the orchestrators — they would import from `.py` files and call functions. Glen's question probed whether Claude understood the correct pattern.

Claude's initial answer leaned toward notebook-as-orchestrator. Glen pushed back, noting that in most ML repos he'd seen, the `.py` files are run directly from the command line. Claude acknowledged the correction and explained both patterns:

- **Notebook-as-orchestrator:** common in research/analysis contexts
- **Script-as-pipeline:** the correct pattern for ML engineering — `.py` files run standalone, outputs written to disk, notebooks open those outputs for inspection

Claude then confirmed that script-as-pipeline was the right approach for this project and restructured the plan accordingly, adding `if __name__ == "__main__":` blocks and a `Makefile`.

**What happened here:** Claude defaulted to the more notebook-friendly pattern even though Glen had explicitly said "ML engineering." The global instructions were clear, but Claude's initial instinct was to make the notebooks do more work. Glen had to correct it.

---

### 4. "I'd like to make a quick demo... Y is a sine + a quadratic... plus some small gamma noise..."

Glen described the data-generating process in plain language. Before writing any code, Claude flagged three issues:

**Issue 1 — Sine scaling:** If x ∈ [0, 1], then `sin(x)` traverses only ~0 to 0.84 — essentially linear, no cycles. The feature needs to be `sin(2π·k·x)` where k is the number of cycles. Claude raised this unprompted.

**Issue 2 — Y ≥ 0 guarantee:** The sine term can go negative. Near the boundaries where the quadratic is near zero, the deterministic part of Y can dip below zero before noise is added. Claude worked through the math and confirmed specific amplitude constraints.

**Issue 3 — Missing x0 as a feature:** Glen proposed features x1 = x² and x2 = sin(x). Claude pointed out that the quadratic component `4x(1-x) = 4x − 4x²` requires *both* x and x² to be recovered by the model. Without x0 in the feature set, the linear term is unrepresented.

All three were flagged without Glen asking. Glen confirmed: "good catch" on the missing x0 observation.

**On the sine feature, Glen asked a good follow-up:** how would a practitioner discover the correct scaling period if it weren't known? Claude explained the workflow: fit a polynomial-only model to remove the trend, inspect residuals for oscillation, apply FFT to identify the dominant frequency, then encode `sin(2π·k·x)` and `cos(2π·k·x)` using the discovered k. Claude also noted that both sin and cos are needed to avoid assuming a fixed phase.

Glen liked this and asked for the FFT discovery step to be included in the notebook. **This was Claude's suggestion, not Glen's original request.** It made the feature engineering notebook significantly more instructive.

---

### 5. Parameter decisions

Glen set the final parameters:
- k = 5 cycles
- Amplitudes: Claude proposed quadratic peak ~2.0, sine amplitude ~0.5, baseline offset 0.5 (to guarantee Y > 0 at boundaries), gamma noise shape=2, scale=0.05
- n = 200 observations

Claude then built the full pipeline: `dataset.py`, `features.py`, `modeling/train.py`, `modeling/predict.py`, `config.py`, `Makefile`, and three notebooks.

---

### 6. Batch inference scenario

Glen introduced a new requirement: 5 batches of 25 new observations each arrive as CSVs in `data/external/`. Where does the data go? What does the pipeline look like? Where do predictions go?

Claude proposed:
- `data/external/` for incoming CSVs (CCDS v2 convention for third-party data)
- A new `modeling/batch_predict.py` script
- A `predictions/` subdirectory inside `data/processed/` to separate training and batch outputs
- A `predict-batches` Makefile target

Glen confirmed the predictions subdirectory, which required updating `modeling/predict.py` (new save path) and `002_01_model-evaluation.ipynb` (new load path).

Glen also raised a question about data quantization — x rounded to hundredths, y to tenths. He clarified he wasn't asking for QA validation; he just wanted the synthetic batch data to look like real measured data rather than 16-decimal-place floats. Claude applied `np.round(x, 2)` and `np.round(y, 1)` in `generate_batch_data()`.

---

## What Claude got right

- Asked the mandatory session-start questions before writing a line of code
- Flagged the sine scaling issue, the Y ≥ 0 constraint, and the missing x0 feature — all mathematical/statistical concerns that required domain awareness
- Suggested the FFT discovery workflow unprompted, making the demo more instructive
- Suggested both sin and cos features to handle phase freedom
- Correctly applied CCDS v2 directory conventions throughout
- Proactively explained the notebook-vs-script distinction clearly when asked
- Used `config.py` as a single source of truth for all paths and constants

## What Claude got wrong or had to be corrected on

- **pyproject.toml build backend:** Hallucinated `setuptools.backends.legacy:build` — a path that doesn't exist. Required a fix after `conda env create` failed.
- **Notebook-as-orchestrator default:** Even with "ML engineering" explicitly set, Claude's first instinct was to make notebooks do more work. Glen had to redirect to scripts-as-pipeline.
- **`plots.py` is never called in the pipeline:** A `plot_residuals()` utility was created in `plots.py` but the pipeline never calls it. All plotting happens inline in notebooks. For a production pipeline you'd expect at least one figure to be saved to `reports/figures/` as part of `make all`. Claude created the utility but didn't close the loop.
- **`data/interim/` is unused:** The CCDS v2 template includes `data/interim/` for intermediate transformed data. This pipeline goes directly from raw → processed, skipping interim entirely. Not a functional problem but a mild gap in CCDS v2 compliance.

## What was collaborative

- The FFT residual analysis workflow — Claude proposed it, Glen approved
- The batch inference folder structure — discussed and decided jointly
- The `predictions/` subdirectory — Glen asked the right question ("does this affect current prediction files?") which surfaced the downstream update needed in the notebook
- Amplitude and noise parameters — Claude proposed reasonable defaults, Glen confirmed

---

## A note on what this demo does *not* test

This session focused on project setup and pipeline construction, not statistical or ML methodology. Glen owns all domain and experimental design decisions. The interaction here is almost entirely about *code structure* — how to organise a project, how to wire scripts together, what belongs in `.py` vs notebooks. The model itself (linear regression on synthetic data with known coefficients) was chosen precisely because it has a verifiable ground truth that lets Claude's output be checked without deep domain expertise.
