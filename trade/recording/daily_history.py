"""Capture daily strategy equity and publish history for the runner."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading

import requests

from trade.recording.archive import CLIENTS, configured_accounts, sync_archive
from trade.recording.history import connect, initialize_history, register_sources, save_equity
from trade.recording.portfolio_details import publish_portfolio_details
from trade.recording.strategy_curves import publish_strategy_curves

ZONE = timezone.utc
CAPTURE_WINDOW = timedelta(minutes=1)
DAY = timedelta(days=1)
STRATEGY_START = date(2026, 9, 7)


def fetch_equity(source):
    with requests.Session() as session:
        record = source.client(session).snapshot("equity")
    observed = datetime.fromtimestamp(record.created_ms / 1000, ZONE)
    asset, = record.payload["records"]
    return observed, Decimal(asset["equity"])


def capture_equity(directory, accounts, day):
    boundary = datetime.combine(day, time.min, ZONE)
    if not accounts or not boundary <= datetime.now(ZONE) < boundary + CAPTURE_WINDOW:
        return
    errors = []
    with ThreadPoolExecutor(max_workers=4) as pool, closing(connect(directory / "history.sqlite3")) as db:
        jobs = [(source, pool.submit(fetch_equity, source)) for source in accounts]
        for source, job in jobs:
            try:
                observed, equity = job.result()
                if not boundary <= observed < boundary + CAPTURE_WINDOW:
                    raise ValueError("Equity observation outside the UTC midnight window")
                with db:
                    save_equity(db, source.venue, source.account, boundary, observed, equity)
            except Exception as exc:
                errors.append(f"{source.venue} {source.account}: {exc}")
    if errors:
        raise RuntimeError("Daily equity capture failed: " + ", ".join(errors))


class DailyHistoryUpdate:
    def __init__(self, config, output, runner_id, logger, *, is_idle):
        self.config = config
        self.readers = {}
        self.managers = {}
        self.strategy_ids = []
        self.output = Path(output)
        self.runner_id = runner_id
        self.logger = logger
        self.is_idle = is_idle
        self.stop = threading.Event()
        self.refresh = threading.Event()
        self.details_changed = threading.Event()
        self.threads = (
            threading.Thread(target=self._run, name="daily-history-update", daemon=True),
            threading.Thread(target=self._run_archive, name="daily-history-archive", daemon=True),
            threading.Thread(target=self._run_details, name="portfolio-details", daemon=True),
        )

    def register(self, pipelines):
        sources = {}
        for pipeline in pipelines:
            spec = pipeline.spec
            venue = spec.venue_config.venue
            account = str(spec.venue_config.trader_login) if venue == "ctrader" else spec.account_id
            sources[spec.strategy_id] = (venue, account, pipeline.start_time)
            if venue in CLIENTS:
                self.strategy_ids.append(spec.strategy_id)
                self.managers[venue, account] = pipeline.venue.manager
            elif spec.enable:
                self.readers[venue, account] = pipeline.venue.get_account_equity
        register_sources(self.output, sources)

    def _capture_other_venues(self, boundary):
        for (venue, account), read in self.readers.items():
            if self.stop.is_set() or not boundary <= datetime.now(ZONE) < boundary + CAPTURE_WINDOW:
                break
            try:
                equity = read()
                observed = datetime.now(ZONE)
                if observed < boundary + CAPTURE_WINDOW:
                    with closing(connect(self.output / "history.sqlite3")) as db, db:
                        save_equity(db, venue, account, boundary, observed, equity)
            except Exception:
                self.logger.exception("Daily equity unavailable for %s account %s", venue, account)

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
                if datetime.now(ZONE) < boundary + CAPTURE_WINDOW:
                    for manager in self.managers.values():
                        manager.changed.set()
                self._capture_other_venues(boundary)
                result = self._update(day)
                if result and not self.stop.is_set():
                    self.logger.warning("Daily strategy update failed | exit=%s", result)
                    now = datetime.now(ZONE)
                    retry = timedelta(seconds=5) if now < boundary + CAPTURE_WINDOW else timedelta(minutes=5)
                    next_run = min(next_run, now + retry)
            except Exception:
                self.logger.exception("Daily strategy update failed")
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
                    self.logger.warning("Daily Strategy archive failed | exit=%s", result)
                    next_run = min(next_run, datetime.now(ZONE) + timedelta(minutes=5))
            except Exception:
                self.logger.exception("Daily Strategy archive failed")
                next_run = min(next_run, datetime.now(ZONE) + timedelta(minutes=5))
            self.stop.wait(max(0, (next_run - datetime.now(ZONE)).total_seconds()))

    def _run_details(self):
        directory = self.output
        strategy_ids = self.strategy_ids
        if not strategy_ids:
            return
        while not self.stop.is_set():
            self.details_changed.clear()
            day = datetime.now(ZONE).date()
            try:
                if not publish_portfolio_details(
                    directory, strategy_ids, STRATEGY_START, self.runner_id,
                    lambda: not self.stop.is_set() and self.is_idle(),
                ):
                    self.stop.wait(2)
                    continue
            except (ValueError, OSError, sqlite3.Error):
                self.logger.exception("Strategy portfolio details update failed")
                self.stop.wait(60)
                continue
            midnight = datetime.combine(day + DAY, time.min, ZONE)
            self.details_changed.wait(max(0, (midnight - datetime.now(ZONE)).total_seconds()))

    def _update(self, day, *, archive_only=False):
        command = [
            sys.executable, "-m", "trade.recording.daily_history",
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
    directory = args.output
    accounts = configured_accounts(args.config)
    if args.archive_only:
        return sync_archive(directory / "history.sqlite3", accounts, args.output / "execution_traces")
    with closing(connect(directory / "history.sqlite3")) as db:
        initialize_history(db)
        managed = set(db.execute("SELECT DISTINCT venue,account_id FROM logical_accounts"))
    capture_equity(directory, [s for s in accounts if (s.venue, s.account) not in managed], args.day)
    publish_strategy_curves(directory, args.config, args.day - DAY)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
