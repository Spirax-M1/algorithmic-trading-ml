"""Convert an MT5 Python API export whose naive timestamps are verified UTC bar opens."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from .core import Bars, CSV_COLUMNS, utc_time, validate


def convert(source, output, timeframe_minutes, completed_by):
    if timeframe_minutes <= 0 or 1440 % timeframe_minutes:
        raise ValueError('Timeframe must be a positive whole-minute divisor of one day')
    duration = timedelta(minutes=timeframe_minutes)
    cutoff = utc_time(completed_by)
    timestamps, prices = [], []
    with source.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream, strict=True)
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)) or not set(CSV_COLUMNS).issubset(columns):
            raise ValueError('CSV must contain unique time,open,high,low,close columns')
        for row in reader:
            try:
                if None in row or None in row.values():
                    raise ValueError('expected the same number of fields as in the header')
                raw_time = row['time']
                timestamp = datetime.fromisoformat(raw_time)
                if (timestamp.tzinfo is not None or len(raw_time) != 19
                        or raw_time[10] not in ' T'):
                    raise ValueError('expected a naive epoch-derived YYYY-MM-DD HH:MM:SS timestamp')
                if (timestamp.hour * 60 + timestamp.minute) % timeframe_minutes or timestamp.second:
                    raise ValueError('timestamp is off the declared timeframe grid')
                timestamps.append(timestamp.replace(tzinfo=timezone.utc))
                prices.append([float(row[column]) for column in CSV_COLUMNS[1:]])
            except ValueError as exc:
                raise ValueError(f'CSV line {reader.line_num}: {exc}') from exc
    bars = validate(Bars(tuple(t.isoformat() for t in timestamps), np.asarray(prices)))
    included = len(timestamps)
    while included and cutoff - timestamps[included-1] < duration:
        included -= 1
    if included < 80:
        raise ValueError('Need at least 80 completed bars by the export cutoff')
    deltas = [b-a for a, b in zip(timestamps[:included-1], timestamps[1:included])]
    with source.open('rb') as stream:
        source_sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
    with output.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(CSV_COLUMNS)
        writer.writerows((t, *p) for t, p in zip(bars.time[:included], bars.prices[:included]))
    return {
        'source_sha256': source_sha256,
        'source_rows': len(timestamps),
        'rows': included,
        'first_bar_utc': bars.time[0],
        'last_bar_utc': bars.time[included-1],
        'completed_by_utc': cutoff.isoformat(),
        'timeframe_minutes': timeframe_minutes,
        'gaps': sum(delta > duration for delta in deltas),
        'max_step_minutes': int(max(deltas) / timedelta(minutes=1)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--confirm-utc-bar-opens', action='store_true', required=True,
                        help='Confirm the exporter formatted MT5 API epochs without shifting them')
    parser.add_argument('--timeframe-minutes', type=int, required=True)
    parser.add_argument('--completed-by', required=True, help='Verified UTC completion cutoff')
    args = parser.parse_args()
    try:
        audit = convert(args.source, args.output, args.timeframe_minutes, args.completed_by)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
