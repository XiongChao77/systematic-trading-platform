"""Capture daily strategy equity and publish history for the runner."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
import os
from pathlib import Path
import subprocess
import sys
import threading

import requests

from trade.recording.archive import CLIENTS, configured_accounts, sync_archive
from trade.recording.history import connect, initialize_history, register_sources, save_equity
from trade.recording.history_report import day_stamp, rebate_timings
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
        self.config = Path(config)
        self.readers = {}
        self.managers = {}
        self.strategy_ids = []
        self.output = Path(output)
        self.runner_id = runner_id
        self.logger = logger
        self.is_idle = is_idle
        self.stop = threading.Event()
        self.details_changed = threading.Event()
        self.archive_day = None
        self.details_day = None
        self.curves_day = None
        self.checked = day_stamp(datetime.now(ZONE).date(), ZONE)
        self.capture_thread = threading.Thread(target=self._capture, name="midnight-equity", daemon=True)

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

    def start(self, scheduler):
        for manager in self.managers.values():
            if manager.bnb:
                manager.bnb.rebates_changed = self.details_changed
        scheduler.add("history-archive", self.archive)
        scheduler.add("portfolio-details", self.details)
        scheduler.add("strategy-curves", self.curves)
        self.capture_thread.start()

    def close(self):
        self.stop.set()
        if self.capture_thread.ident is not None:
            self.capture_thread.join(timeout=8)

    def _capture(self):
        """Only the UTC observation has a deadline independent of trading activity."""
        while not self.stop.is_set():
            now = datetime.now(ZONE)
            boundary = datetime.combine(now.date(), time.min, ZONE)
            next_run = boundary + DAY
            if now < boundary + CAPTURE_WINDOW:
                try:
                    for manager in self.managers.values():
                        manager.changed.set()
                    self._capture_other_venues(boundary)
                    unmanaged = [
                        source for source in configured_accounts(self.config)
                        if (source.venue, source.account) not in self.managers
                    ]
                    capture_equity(self.output, unmanaged, boundary.date())
                except Exception:
                    self.logger.exception("Midnight equity capture failed")
                    next_run = min(next_run, datetime.now(ZONE) + timedelta(seconds=5))
            self.stop.wait(max(0, (next_run - datetime.now(ZONE)).total_seconds()))

    def archive(self):
        now = datetime.now(ZONE)
        day = now.date()
        if self.archive_day == day or now < datetime.combine(day, time.min, ZONE) + CAPTURE_WINDOW:
            return
        if self._update(day, archive_only=True):
            return
        self.archive_day = day
        self.details_changed.set()
        self.curves_day = None

    def details(self):
        day = datetime.now(ZONE).date()
        if not self.strategy_ids or (self.details_day == day and not self.details_changed.is_set()):
            return
        # A late credit can change a curve already published at midnight.
        boundary = day_stamp(day, ZONE)
        with closing(connect(self.output / "history.sqlite3")) as db:
            db.execute("BEGIN")
            credits = [
                (trade, released) for key in self.strategy_ids
                for trade, released, _ in rebate_timings(db, key, released_since=self.checked)
            ]
        if credits:
            self.checked = max(released for _, released in credits) + 1
            if any(trade < boundary for trade, _ in credits):
                self.curves_day = None
        if publish_portfolio_details(
            self.output, self.strategy_ids, STRATEGY_START, self.runner_id, self.is_idle,
        ):
            self.details_day = day
            self.details_changed.clear()

    def curves(self):
        day = datetime.now(ZONE).date()
        if self.curves_day != day and self._update(day) == 0:
            self.curves_day = day

    def _update(self, day, *, archive_only=False):
        command = [
            sys.executable, "-m", "trade.recording.daily_history",
            "--config", str(self.config), "--output", str(self.output),
            "--day", str(day),
        ]
        command.append("--archive-only" if archive_only else "--curves-only")
        with subprocess.Popen(command, cwd=Path(__file__).resolve().parents[2]) as child:
            while child.poll() is None:
                if self.stop.wait(0.5) or not self.is_idle():
                    child.terminate()
                    try:
                        return child.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        return child.wait()
            if child.returncode:
                self.logger.warning("History task failed | archive=%s exit=%s", archive_only, child.returncode)
            return child.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--day", required=True, type=date.fromisoformat)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--archive-only", action="store_true")
    modes.add_argument("--curves-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    directory = args.output
    if args.curves_only:
        publish_strategy_curves(directory, args.config, args.day - DAY)
        return 0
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
