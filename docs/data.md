# Preparing real data

Two local MT5-derived exports have been evaluated. See the [exploratory experiment](experiment-mt5.md) for the data checks and limitations.

For each dataset, record locally:

- Instrument, broker/provider, export date and covered period.
- Whether timestamps denote bar opens or closes, source timezone and daylight-saving behavior.
- Timeframe, gaps, duplicate timestamps and whether the last bar was still forming.
- Whether OHLC represents bid, ask or another price series; units of spread/volume if supplied.
- Source checksum and permission to use or redistribute the data.

The current loader accepts exactly `time,open,high,low,close`, with explicit UTC timestamps, positive finite prices and consistent OHLC bounds. Convert only after verifying the source semantics. MT5's native tab-delimited/date/time exports are not automatically interpreted. Keep the original file unchanged and record conversion decisions. Do not invent UTC by attaching a timezone to an unknown local timestamp.

Use a single instrument and timeframe per run. Supply at least 80 completed bars; that minimum exercises the software and is not a statistically sufficient research sample. Missing intervals are not synthesized. The loader checks ordering and OHLC consistency, not data provenance or a trading calendar.

## Convert an MT5 Python API export

Use the converter when the source is comma-delimited, contains the five required fields and its naive timestamps were formatted directly from MT5 API epoch seconds. Verify the export code before confirming that they are UTC bar opens. This applies to code such as `pd.to_datetime(frame["time"], unit="s")` on the output of [MT5 Python `copy_rates_range`](https://www.mql5.com/en/docs/python_metatrader5/mt5copyratesrange_py). The same confirmation is unsuitable for ambiguous broker-local exports.

Create the output's parent directory first. Supply the known timeframe and a UTC cutoff by which the final included bar must have closed. The converter checks the time grid, ordering and OHLC, copies only the timestamp and OHLC fields, and keeps gaps intact. It prints an audit with counts, maximum timestamp step and a source checksum. Keep that audit locally alongside the canonical CSV.

```sh
python -m trading_research.mt5_csv raw.csv artifacts/bars.csv --confirm-utc-bar-opens --timeframe-minutes 5 --completed-by 2026-02-01T00:00:00Z
```

## Evaluate

Run from the repository root:

```sh
python -m trading_research --csv artifacts/bars.csv --holdout-start 2025-10-01T00:00:00Z --cost-bps 2 --output artifacts/real-data-01
```

Choose and record the cutoff and cost assumptions before reviewing results. The example uses a fixed scenario for costs. CSVs and generated artifacts are ignored by Git. Publish data or detailed reports only with permission to redistribute their contents. The offline pipeline requires no account information or credentials.
