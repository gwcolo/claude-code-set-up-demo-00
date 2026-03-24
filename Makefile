SHELL = /bin/bash
CONDA_ENV = claude-code-set-up-demo-00
PYTHON = conda run --no-capture-output -n $(CONDA_ENV) python

.PHONY: all data features train predict predict-batches clean

## all             : run the full training pipeline (data → features → train → predict)
all: predict

## data            : generate training data + batch CSVs
data:
	$(PYTHON) -m claude_code_set_up_demo_00.dataset

## features        : engineer features → data/processed/features.csv
features: data
	$(PYTHON) -m claude_code_set_up_demo_00.features

## train           : fit model → models/linear_model.pkl
train: features
	$(PYTHON) -m claude_code_set_up_demo_00.modeling.train

## predict         : generate training predictions → data/processed/predictions/train_predictions.csv
predict: train
	$(PYTHON) -m claude_code_set_up_demo_00.modeling.predict

## predict-batches : run inference on all batches in data/external/
##                   requires: make all (model must be trained first)
predict-batches:
	$(PYTHON) -m claude_code_set_up_demo_00.modeling.batch_predict

## clean           : remove all pipeline outputs
clean:
	rm -f data/raw/raw.csv \
	      data/external/batch_*.csv \
	      data/processed/features.csv \
	      data/processed/predictions/train_predictions.csv \
	      data/processed/predictions/batch_*_predictions.csv \
	      models/linear_model.pkl
