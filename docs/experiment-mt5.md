# Exploratory MT5 baseline

Run on 26 November 2026 with Python 3.12.14 and NumPy 2.3.5. The experiment uses local historical EUR/USD and GBP/USD M5 exports. The baseline settings, cutoff and cost scenario were fixed before inspecting the scores.

## Input checks

The matching exporter requests M5 bars with `copy_rates_range` and formats the returned epoch seconds with `pd.to_datetime(..., unit="s")`. The [MT5 Python API reference](https://www.mql5.com/en/docs/python_metatrader5/mt5copyratesrange_py) documents UTC bar opens. The converter restores the UTC offset on that basis. The exporter used naive datetimes in the range request, so coverage here comes from the actual first and last rows.

The CSVs are derived exports. Their exporter computed indicators and dropped incomplete feature rows before writing. The experiment uses the OHLC fields only and derives features again. Both files had unique increasing timestamps on the five-minute grid, with positive finite OHLC values and valid high/low bounds. Large gaps include weekend closures and smaller gaps may reflect missing bars. The largest open-to-open interval was 2,945 minutes in each input. Gaps were retained and the model used the next observed bar.

| Pair | Source bars | Bars used | Steps longer than 5 min in bars used |
| --- | ---: | ---: | ---: |
| EUR/USD | 154,872 | 151,992 | 110 |
| GBP/USD | 154,861 | 151,981 | 118 |

## Protocol

Both converted series start on 18 January 2024 at 04:00 UTC. Conversion includes bars closed by 1 February 2026 at 00:00 UTC, ahead of the saved export tails. The last included bar opens on 30 January 2026 at 22:55 UTC. The holdout starts with the signal bar at 00:00 UTC on 1 October 2025. Use the two commands in [data preparation](data.md), with one output directory per instrument.

The [methodology](methodology.md) uses fixed logistic settings and three purged development folds. Active strategies take a separate unlevered position each execution bar, charged 2 basis points per round trip. This is a fixed cost scenario. The files' spread field and broker execution costs were not calibrated for this experiment.

## Held-out results

Returns are compounded from bar-close equity. Returns and accuracy are rounded to two decimal places.

| Pair | Train samples | Test samples | Logistic accuracy | Majority accuracy | Logistic net | Always-long net | Always-short net | No-trade net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EUR/USD | 127,225 | 24,755 | 51.29% | 51.18% | −99.29% | −99.28% | −99.31% | 0.00% |
| GBP/USD | 127,217 | 24,752 | 51.10% | 50.92% | −99.31% | −99.26% | −99.33% | 0.00% |

The logistic strategy was slightly more accurate than the majority classifier but underperformed always-long and cash after costs. Its average gross return per trade was about +0.0025 basis points for EUR/USD and −0.0083 for GBP/USD, before the 2 basis points charged on each of roughly 25,000 trades per pair. No statistical significance was measured. The currency pairs share the same dates and a common USD exposure. Completeness against the broker calendar, quote-side semantics, prior use of these periods and live fill quality remain unverified. Treat the results as exploratory and use a fresh holdout for future model selection.
