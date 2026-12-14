# CS549 — Traffic Speed Forecasting

## Project Overview

This project investigates traffic speed forecasting using a multilayer perceptron (MLP) on the METR-LA dataset. The model uses 60 minutes of historical traffic observations to predict traffic speeds for the following 60 minutes.

The final model (FEAT-04) incorporates per-sensor standardization, temporal features, and historical traffic observations from the three geographically nearest sensors.

## Team Members

- Gabriel Thomas
- Mrunal Natu
- Zareeb Lorenzana

## Installation

Install project dependencies using `uv`:

```bash
uv sync --locked
```

Ensure the provided dataset files are available in the `data/` directory.

## Training

Train the final spatiotemporal MLP:

```bash
uv run train.py
```

The best model checkpoint is saved to `checkpoints/FEAT-04.pt` based on validation MAE.

## Prediction

Generate validation metrics and the leaderboard submission:

```bash
uv run predict.py
```

Output: `submission_FEAT-04.csv`

## Baseline Models

```bash
uv run baselines/baseline_1_linear_regression.py
uv run baselines/baseline_2_historical_average.py
```

## Prediction Error Analysis

```bash
uv run error_analysis.py
```

Results and visualizations are saved in the `error_analysis/` directory.

## Experimental Results

| Model | Validation MAE | RMSE |
|---|---:|---:|
| Persistence | 3.8694 | 7.5340 |
| Historical Average | 4.5523 | 8.3179 |
| Linear Regression | 3.8408 | 6.8767 |
| Reference MLP | 3.5989 | 6.9358 |
| Optimized MLP (OPT-01) | 3.5794 | 6.9289 |
| Standardized MLP (FEAT-01) | 3.6894 | 6.8669 |
| Spatiotemporal MLP (FEAT-04) | **3.5074** | **6.4106** |

The final model achieved a validation MAPE of 9.5301%, see final report.

## Repository Structure

| Path | Description |
|---|---|
| `baselines/` | Baseline implementations |
| `models/` | MLP architecture and feature engineering |
| `data/` | METR-LA dataset |
| `plots/` | Experimental training curves |
| `error_analysis/` | Prediction error analysis results |
| `evaluation/` | Evaluation metrics |
| `starter_code/` | Provided dataset and submission utilities |
| `train.py` | Final model training |
| `predict.py` | Model inference and submission generation |
| `error_analysis.py` | Prediction error analysis |
| `plot.py` | Training curve visualization |

## Reproducibility

The final model was trained for 20 epochs using Adam, a learning rate of 0.001, a batch size of 1024, weight decay of 0.001, and a random seed of 0.

Model checkpoints and generated submission files are excluded from git. Training must be completed before running inference or prediction error analysis. Some machine-machine variation may produce different numbers.