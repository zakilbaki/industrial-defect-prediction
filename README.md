# Industrial Defect Prediction

Risk ranking for starter-motor quality inspection using measurements from assembly stations: torque, angle, force, current, and voltage.

The project combines exploratory analysis, process-based features, chronological experiments, and a reusable Elastic Net baseline. Evaluation emphasizes rare defects and inspection volume.

## Recorded notebook test

The final notebook experiment evaluates **5,178 products**, including **42 defects**.

| Metric | Result |
| --- | ---: |
| AUROC | 0.6979 |
| Average precision | 0.0155 |
| Defects identified | 29 / 42 |
| False alerts | 1,415 |
| Recall | 69.05% |
| Precision | 2.01% |

These results belong to the notebook's ensemble and PCA post-processing experiment at threshold 0.476. They are separate from the reusable Elastic Net pipeline in `src/`. The output is an inspection-priority score, with its review volume made explicit.

[Complete analysis and recorded outputs](notebooks/industrial_defect_prediction.ipynb)

![29 of 42 defects detected](docs/assets/notebook-test.png)

## Two experimental paths

| Path | Content | Evaluation evidence |
| --- | --- | --- |
| Notebook study | Statistical exploration, representations, model search, ensembles, PCA post-processing | Saved validation and test outputs |
| Reusable baseline | Trace parsing, process features, past-only rolling statistics, Elastic Net | Metrics written by the training command on the supplied data |

The notebook compares linear models, One-Class SVM, XGBoost, an autoencoder, an MLP, and voting ensembles. It also examines missingness, correlations, PCA, feature relevance, and prediction errors.

## Reusable feature pipeline

![Technical architecture](docs/assets/architecture.svg)

[Diagram source](docs/visuals/visual_spec.json)

Process features encode paired torque and angle differences, force ratios, current/voltage relationships, and an explicit missingness indicator. Rolling z-scores use shifted observations from earlier products. Imputation and robust scaling are fitted on the training partition.

## Recorded development stages

| Notebook stage | AUROC | Average precision |
| --- | ---: | ---: |
| Validation ensemble | 0.6991 | 0.0374 |
| Validation with PCA post-processing | 0.7176 | 0.0397 |
| Chronological test | 0.6979 | 0.0155 |

Validation stages include model and post-processing selection. Their scores are not independent test estimates.

## Run the baseline

Requires Python 3.11+ and the challenge training CSVs.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

PYTHONPATH=src python -m industrial_defect_prediction.train \
  --training-inputs data/traininginputs.csv \
  --training-output data/trainingoutput.csv
```

The command writes `artifacts/model.joblib` and `artifacts/metrics.json`, including partition sizes and class prevalence. See [dataset setup](data/README.md). Only load model artifacts from a trusted source.

## Verify

```bash
python -m pip install -r requirements-dev.txt
ruff check --select E9,F63,F7,F82 src tests
pytest -q
```

[Features](src/industrial_defect_prediction/features.py) · [Model and chronological split](src/industrial_defect_prediction/modeling.py) · [Training command](src/industrial_defect_prediction/train.py)
