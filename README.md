# PyCaret for Low-Code Time Series Forecasting in Python

This project demonstrates using PyCaret for low-code time series forecasting.

## Business context

PyCaret is a low-code machine learning library that simplifies the process of building and deploying machine learning models. With the release of its time series module, PyCaret makes time series forecasting more accessible, offering robust tools for automated model selection, tuning, and evaluation.

PyCaret is a single framework for automation, model management, and deployment. It supports traditional statistical models like ARIMA and modern machine learning algorithms such as LightGBM and XGBoost.

The end-to-end workflow capabilities streamline the entire modeling process from initial data preprocessing through feature engineering and final deployment. You run the code and it does a LOT of stuff.

## Article

Medium article: [PyCaret for Low-Code Time Series Forecasting in Python](https://medium.com/@kylejones_47003/pycaret-for-low-code-time-series-forecasting-in-python-d3ceca00c2b5)

## Project Structure

```
.
├── README.md
├── article.md                     # The article as published
├── 2025-01-17_PyCaret-for-Low-Code-Time-Series-Forecasting-in-Python-d3ceca00c2b5.py  # Article example
├── PyCaret for Low-Code Time Series Forecasting in Python.ipynb   # Companion notebook (+ .py export)
├── annimations_and_pycaret.ipynb  # Animation notebooks (+ .py exports)
├── ts_animations/                 # Animation classes split from the notebooks
├── legacy/                        # Original single-file animation script
├── article.mplstyle               # Shared matplotlib style
├── pyproject.toml / uv.lock       # Dependencies
└── tests/                         # Smoke tests
```

## Quick start

```bash
uv sync
uv run --with jupyter jupyter lab
```

Open the companion notebook `PyCaret for Low-Code Time Series Forecasting in Python.ipynb` or the animation
notebooks. Plotting code loads `article.mplstyle` for a consistent figure style.

## PyCaret Features

PyCaret provides:
- Low-code interface: Minimal code for complex workflows
- Model comparison: Automatically compare multiple models
- Auto-tuning: Automatic hyperparameter tuning
- Multiple algorithms: ARIMA, Prophet, Exponential Smoothing, etc.

## Caveats

- By default, generates synthetic time series data.
- PyCaret requires proper time series format (datetime index).
- Full PyCaret functionality requires additional setup steps.

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk. Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).