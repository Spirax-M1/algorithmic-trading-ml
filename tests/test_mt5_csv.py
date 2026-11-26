import csv
from datetime import datetime, timedelta
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from trading_research.core import read_csv
from trading_research.mt5_csv import convert


class MT5ConversionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / 'mt5.csv'
        self.output = Path(directory.name) / 'bars.csv'
        self.cutoff = '2024-01-01T07:01:00Z'
        start = datetime(2024, 1, 1)
        self.rows = [[(start + timedelta(minutes=i*5)).isoformat(sep=' '),
                      1, 2, 1, 2, ''] for i in range(86) if i != 5]

    def write_source(self):
        with self.source.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['time', 'open', 'high', 'low', 'close', 'time_diff'])
            writer.writerows(self.rows)

    def test_conversion_keeps_gaps_and_only_completed_bars(self):
        self.write_source()
        original = self.source.read_bytes()
        report = convert(self.source, self.output, 5, self.cutoff)
        bars = read_csv(self.output)
        self.assertEqual(len(bars.time), 83)
        self.assertEqual(bars.time[0], '2024-01-01T00:00:00+00:00')
        self.assertEqual(bars.time[-1], '2024-01-01T06:55:00+00:00')
        self.assertEqual(report['gaps'], 1)
        self.assertEqual(report['max_step_minutes'], 10)
        with self.assertRaises(FileExistsError):
            convert(self.source, self.output, 5, self.cutoff)
        self.assertEqual(bars.time, read_csv(self.output).time)
        self.assertEqual(original, self.source.read_bytes())

    def test_invalid_rows_leave_no_output(self):
        for column, value in [(0, '2024-01-01 00:04:00'),
                              (0, '2024-01-01 00:00:00+00:00'),
                              (0, self.rows[1][0]), (2, 1.5)]:
            with self.subTest(value=value):
                previous = self.rows[0][column]
                self.rows[0][column] = value
                self.write_source()
                self.rows[0][column] = previous
                with self.assertRaises(ValueError):
                    convert(self.source, self.output, 5, self.cutoff)
                self.assertFalse(self.output.exists())

    def test_cli_requires_explicit_confirmation(self):
        self.write_source()
        command = [sys.executable, '-m', 'trading_research.mt5_csv',
                   str(self.source), str(self.output), '--timeframe-minutes', '5',
                   '--completed-by', self.cutoff]
        rejected = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(rejected.returncode, 2)
        self.assertIn('--confirm-utc-bar-opens', rejected.stderr)
        accepted = subprocess.run(command + ['--confirm-utc-bar-opens'],
                                  capture_output=True, text=True)
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
