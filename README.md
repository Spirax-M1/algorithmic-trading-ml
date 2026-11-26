# Time-series ML research

Developed by **Salvatore ([Spirax-M1](https://github.com/Spirax-M1))**.

An offline reference pipeline for evaluating directional models without mixing future observations into training. The maintained implementation uses a small logistic classifier, explicit execution timing, chronological evaluation and comparison baselines.

**Status: research rebuild.** The first [exploratory MT5 evaluation](docs/experiment-mt5.md) produced negative simulated net returns on both currency pairs under the fixed cost scenario. The synthetic demo checks the pipeline. V26/V29 are archived with execution disabled under [`legacy/`](legacy/).

## Run

Python 3.11+ and NumPy are required. From the repository root:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m trading_research --demo
```

On Windows, activate with `.venv\Scripts\activate` instead. Choose a fresh `--output` directory for each run. The experiment writes `artifacts/report.json` and `artifacts/model.json`. Reports include source and dataset fingerprints, timestamped test observations, environment versions, split timestamps, development-fold scores, held-out classification metrics and net returns for four strategies. Model parameters are stored as JSON.

To use your own data:

```sh
python -m trading_research --csv prices.csv --holdout-start 2025-10-01T00:00:00Z --cost-bps 2 --output artifacts/experiment-01
```

The exact CSV header is `time,open,high,low,close`. Timestamps denote bar opens, must be unique, increasing and explicitly UTC (for example `2024-01-01T00:00:00+00:00`). Supply at least 80 completed bars for a single instrument and consistent timeframe. Do not include a currently forming bar. The reader rejects missing, non-finite and inconsistent OHLC values. No interpolation is performed.

## Experiment design

1. Four features use observations available at the close of signal bar t. The initial ten bars remain undefined and are excluded.
2. The target is the direction from open to close of bar t+1. A simulated position enters at that next open and exits at its close.
3. Three expanding development folds precede the final holdout. Use an explicit UTC cutoff to align runs by date, or omit it for the default 20% holdout. Samples whose labels reach the validation boundary are purged.
4. Each model fits its normalization using its training subset only. Logistic optimization settings are fixed; there is no hyperparameter or threshold search on the holdout.
5. Compare the classifier against always-long, always-short and no-trade strategies. Classification also includes a training-majority baseline.

Every active bar is a separate trade charged the specified round-trip cost in basis points. Capital compounds with unlevered returns; drawdown is measured at bar closes including initial capital. Costs are simplified, with no financing, liquidity, bid/ask execution, intrabar drawdown or margin model. Signals at the close followed by fills at the next open assume negligible processing delay. Missing calendar intervals are retained: “next bar” means next observed bar.

## What this demonstrates

- Causal features and purged chronological splits.
- One feature schema and model implementation for fitting and prediction.
- Regression tests that perturb future data and verify past features and fitted models stay unchanged.
- Explicit assumptions, serializable artifacts and baseline comparisons.

## Repository

- `trading_research/`: maintained NumPy pipeline and CLI.
- `tests/`: timing, cost, data-validation and reproducibility regression tests.
- `docs/audit.md`: source-based review of the original experiments.
- `legacy/`: historical code and documentation, not supported for execution.

## Next research milestones

- Obtain a fresh, documented export and freeze a new holdout before changing the model.
- Compare library-backed logistic regression and XGBoost on the same features and information cutoffs, with tuning confined to development folds.
- Evaluate spread and cost sensitivity on data with documented quote semantics.

See [LICENSE](LICENSE). Contributions should include a regression test for the failure being addressed.

## Continuing this work

The active draft is [PR #1](https://github.com/Spirax-M1/algorithmic-trading-ml/pull/1), branch `rebuild/reproducible-research`. Start with [RESUME.md](docs/RESUME.md) on another computer.

- [Methodology and limitations](docs/methodology.md)
- [Data preparation](docs/data.md)
- [Source audit](docs/audit.md)
- [Contributing](CONTRIBUTING.md)

Contact: [smanciagli1@outlook.com](mailto:smanciagli1@outlook.com).
