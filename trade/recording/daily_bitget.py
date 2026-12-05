"""Capture settled Bitget portfolio equity and publish daily performance."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading

import requests

from trade.recording.archive_bitget import BitgetHistory, configured_accounts, connect, sync_archive
from trade.recording.bitget_portfolio_details import publish_portfolio_details
from trade.recording.strategy_curves import publish_strategy_curves

ZONE = timezone.utc
CAPTURE_WINDOW = timedelta(minutes=1)
DAY = timedelta(days=1)
STRATEGY_START = date(2026, 9, 7)


def fetch_equity(directory):
    with requests.Session() as session:
        result = BitgetHistory(session, directory).get("account/accounts")
    assets = [asset for asset in result["data"] if asset["marginCoin"] == "USDT"]
    if len(assets) != 1:
        raise ValueError("Expected one Bitget USDT equity record")
    equity = Decimal(assets[0]["accountEquity"])
    if not equity.is_finite() or equity < 0:
        raise ValueError("Invalid Bitget USDT equity")
    observed = datetime.fromtimestamp(int(result["requestTime"]) / 1000, ZONE)
    return observed, equity


def capture_equity(accounts, boundary):
    with ThreadPoolExecutor(max_workers=4) as pool:
        observations = list(pool.map(fetch_equity, accounts.values()))
    if not all(boundary <= observed < boundary + CAPTURE_WINDOW for observed, _ in observations):
        raise ValueError("Bitget equity observations fall outside the UTC midnight capture window")
    return {
        "valuation_at": boundary.isoformat(),
        "as_of": max(observed for observed, _ in observations).isoformat(),
        "equity": float(sum(equity for _, equity in observations)),
        "account_equity": {
            account: float(equity) for account, (_, equity) in zip(accounts, observations, strict=True)
        },
    }


def daily_equity_snapshots(directory, accounts, day):
    directory.mkdir(parents=True, exist_ok=True)
    boundary = datetime.combine(day, time.min, ZONE)
    settled_day = day - DAY
    account_set = json.dumps(sorted(accounts))

    with closing(connect(directory / "history.sqlite3")) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS utc_daily_equity (
            account_set TEXT NOT NULL, day TEXT NOT NULL, payload TEXT NOT NULL,
            PRIMARY KEY (account_set, day)
        )""")
        existing = db.execute(
            "SELECT 1 FROM utc_daily_equity WHERE account_set=? AND day=?",
            (account_set, str(settled_day)),
        ).fetchone()
        in_capture_window = boundary <= datetime.now(ZONE) < boundary + CAPTURE_WINDOW
        if not existing and settled_day >= STRATEGY_START and in_capture_window:
            snapshot = capture_equity(accounts, boundary)
            with db:
                db.execute(
                    "INSERT OR IGNORE INTO utc_daily_equity VALUES (?, ?, ?)",
                    (account_set, str(settled_day), json.dumps(snapshot, allow_nan=False)),
                )
        db.execute("BEGIN")
        snapshots = [
            {"date": observed_day, **json.loads(payload)}
            for observed_day, payload in db.execute(
                """SELECT day, payload FROM utc_daily_equity
                   WHERE account_set=? AND day BETWEEN ? AND ? ORDER BY day""",
                (account_set, str(STRATEGY_START), str(settled_day)),
            )
        ]

    return snapshots


class DailyBitgetUpdate:
    def __init__(self, config, output, runner_id, logger, *, is_idle):
        self.config = config
        self.output = Path(output)
        self.runner_id = runner_id
        self.logger = logger
        self.is_idle = is_idle
        self.stop = threading.Event()
        self.refresh = threading.Event()
        self.details_changed = threading.Event()
        self.threads = (
            threading.Thread(target=self._run, name="daily-bitget-update", daemon=True),
            threading.Thread(target=self._run_archive, name="daily-bitget-archive", daemon=True),
            threading.Thread(target=self._run_details, name="bitget-portfolio-details", daemon=True),
        )

    def start(self):
        for thread in self.threads:
            thread.start()

    def close(self):
        self.stop.set()
        self.details_changed.set()
        self.refresh.set()
        for thread in self.threads:
            if thread.ident is not None:
                thread.join(timeout=8)

    def _run(self):
        while not self.stop.is_set():
            self.refresh.clear()
            day = datetime.now(ZONE).date()
            boundary = datetime.combine(day, time.min, ZONE)
            next_run = boundary + DAY
            try:
                result = self._update(day)
                if result and not self.stop.is_set():
                    self.logger.warning("Daily Bitget update failed | exit=%s", result)
                    now = datetime.now(ZONE)
                    retry = timedelta(seconds=5) if now < boundary + CAPTURE_WINDOW else timedelta(minutes=5)
                    next_run = min(next_run, now + retry)
            except Exception:
                self.logger.exception("Daily Bitget update failed")
                next_run = min(next_run, datetime.now(ZONE) + timedelta(minutes=5))
            self.refresh.wait(max(0, (next_run - datetime.now(ZONE)).total_seconds()))

    def _run_archive(self):
        while not self.stop.is_set():
            now = datetime.now(ZONE)
            boundary = datetime.combine(now.date(), time.min, ZONE)
            archive_at = boundary + CAPTURE_WINDOW
            if now < archive_at:
                self.stop.wait((archive_at - now).total_seconds())
                continue
            next_run = archive_at + DAY
            try:
                result = self._update(now.date(), archive_only=True)
                self.details_changed.set()
                if result == 0:
                    self.refresh.set()
                elif not self.stop.is_set():
                    self.logger.warning("Daily Bitget archive failed | exit=%s", result)
                    next_run = min(next_run, datetime.now(ZONE) + timedelta(minutes=5))
            except Exception:
                self.logger.exception("Daily Bitget archive failed")
                next_run = min(next_run, datetime.now(ZONE) + timedelta(minutes=5))
            self.stop.wait(max(0, (next_run - datetime.now(ZONE)).total_seconds()))

    def _run_details(self):
        directory = self.output / "bitget_performance"
        accounts = configured_accounts(Path(self.config))
        while not self.stop.is_set():
            self.details_changed.clear()
            day = datetime.now(ZONE).date()
            try:
                if not publish_portfolio_details(
                    directory, accounts, STRATEGY_START, self.runner_id,
                    lambda: not self.stop.is_set() and self.is_idle(),
                ):
                    self.stop.wait(2)
                    continue
            except (ValueError, OSError, sqlite3.Error):
                self.logger.exception("Bitget portfolio details update failed")
                self.stop.wait(60)
                continue
            midnight = datetime.combine(day + DAY, time.min, ZONE)
            self.details_changed.wait(max(0, (midnight - datetime.now(ZONE)).total_seconds()))

    def _update(self, day, *, archive_only=False):
        command = [
            sys.executable, "-m", "trade.recording.daily_bitget",
            "--config", str(self.config), "--output", str(self.output),
            "--day", str(day),
        ]
        if archive_only:
            command.append("--archive-only")
        with subprocess.Popen(command, cwd=Path(__file__).resolve().parents[2]) as child:
            while child.poll() is None:
                if self.stop.wait(0.5):
                    child.terminate()
                    try:
                        return child.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        return child.wait()
            return child.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--day", required=True, type=date.fromisoformat)
    parser.add_argument("--archive-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    directory = args.output / "bitget_performance"
    accounts = configured_accounts(args.config)
    if args.archive_only:
        return sync_archive(directory / "history.sqlite3", accounts, args.output / "execution_traces")
    snapshots = daily_equity_snapshots(directory, accounts, args.day)
    publish_strategy_curves(directory, args.config, accounts, snapshots, STRATEGY_START, args.day - DAY)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
