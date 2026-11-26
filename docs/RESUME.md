# Resume this project on another computer

Maintained by Salvatore (Spirax-M1). Updated 26 November 2026.

## Active work

Repository: https://github.com/Spirax-M1/algorithmic-trading-ml

Draft PR: https://github.com/Spirax-M1/algorithmic-trading-ml/pull/1

Branch: `rebuild/reproducible-research`. Do not start from main: the rebuild is deliberately unmerged.

```sh
git clone --branch rebuild/reproducible-research https://github.com/Spirax-M1/algorithmic-trading-ml.git
cd algorithmic-trading-ml
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m trading_research --demo --output artifacts/resume-01
```

On Windows use `.venv\Scripts\activate`. No broker, credentials or GPU are needed. Choose a new output directory if an experiment already exists.

## User intent and decisions

Review the GitHub projects one by one, correct them and improve their professional presentation. The first project is this ML repository. Upload progress as a draft so it can be continued from another computer. Rewrite contradictory/generated-looking documentation, remove template placeholders and avoid unsupported performance claims.

The Windows machine inspected on 26 November has local M5 CSVs, historical models and logs. Two exports could be linked to a local MT5 Python downloader and were used for an exploratory evaluation. The exact original V26/V29 datasets and their train/test boundaries remain unverified.

## Completed

- Static audit of the six historical entrypoints and their documentation.
- Archived V26/V29 source under legacy; entrypoints stop before imports or external connections.
- Replaced the supported path with a smaller NumPy logistic baseline using causal features, purged temporal splits, fold-local scaling and fixed settings.
- Added cost-aware comparisons, JSON model/report output, source/data fingerprints and timestamped holdout observations.
- Added input/model validation and protection against overwriting previous experiment files.
- Rewrote all historical Markdown descriptions; old prose remains recoverable at original commit `930e3aa552236727e24ea68f9cec5280d2bd5ed8`.
- Added data instructions, methodology, contribution guide and this handoff.
- Added an opt-in converter for verified MT5 API-derived UTC timestamps, explicit calendar holdouts and an always-short comparator.
- Audited the derived EUR/USD and GBP/USD M5 exports and ran the baseline with a fixed cutoff of 1 October 2025 and 2 bps round-trip cost. The logistic strategy returned approximately −99.3% on both pairs under that cost scenario. The [experiment note](experiment-mt5.md) records the protocol, baselines and limitations. CSVs, checksums, detailed reports, models and logs were kept local.

Local verification for the 26 November update passed 23 tests on Windows with Python 3.12.14 and NumPy 2.3.5. CI runs on Linux and Windows with Python 3.11 and 3.13. Check the workflow run for the current PR head. The four matrix jobs at the session's starting commit `3a8f6431dece83821ecae8e8b2c494103002d826` passed.

## Remaining work

1. Obtain a raw export with documented quote side, provider, spread units, coverage and usage permissions. Set aside a fresh holdout before model selection. Use 1 October 2025 through 30 January 2026 as development data in subsequent comparisons.
2. Compare a library-backed logistic model and XGBoost with identical information cutoffs. Tune only inside development folds. Evaluate spread and cost sensitivity under documented execution assumptions.
3. Consider multi-timeframe features with explicit availability timestamps and future-data-invariance tests. Reintroduce LSTM only for a defined experiment.
4. Keep historical broker execution out of the research pipeline and leave archived entrypoints disabled.
5. Keep PR #1 in draft. Finish reviewing this project before moving to the other GitHub repositories.

## Known limits

The two examined exports share dates and were prefiltered by their historical exporter. The fixed cost is a scenario, and price-side and broker fill assumptions are unverified. The results provide no evidence of profitable execution. Dependencies use a compatible version range. The reference baseline has a different target from V26/V29 and runs offline with NumPy.

## Prompt for a fresh session

“Continue https://github.com/Spirax-M1/algorithmic-trading-ml/pull/1 on branch rebuild/reproducible-research. Read docs/RESUME.md, docs/audit.md and docs/methodology.md first. Inspect current PR and CI status. Keep the PR in draft and update the handoff. Read docs/experiment-mt5.md for the local evaluation and preserve a fresh holdout for future experiments.”
