"""Sync normalized strategy history from read-only exchange clients."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from decimal import DecimalException
import json
import os
from pathlib import Path
import sqlite3
import time

import requests

from trade.recording.history import assign_records, connect, encode, import_traces, initialize_history
from trade.recording.history_records import DAY_MS, STREAMS
from trade.runner.identity import validate_strategy_ids
from trade.venue.live.account_identity import execution_account_id, resolve_crypto_account_id
from trade.venue.live.binance.history import BinanceHistory
from trade.venue.live.bitget.history import BitgetHistory
from trade.venue.live.bybit.history import BybitHistory

CLIENTS = {"bitget": BitgetHistory, "binance": BinanceHistory, "bybit": BybitHistory}
SYNC_ERRORS = (RuntimeError, KeyError, ValueError, TypeError, DecimalException, OSError, sqlite3.Error)


@dataclass
class Source:
    venue: str
    account: str
    directory: Path
    symbols: set[str] = field(default_factory=set)

    def client(self, session):
        client = CLIENTS[self.venue](session, self.directory, self.symbols)
        if execution_account_id(self.venue, client.key) != self.account:
            raise ValueError(f"Credential identity changed for {self.venue} history")
        return client


def configured_accounts(config_path):
    entries = json.loads(config_path.read_text(encoding="utf-8"))["strategy"]
    validate_strategy_ids(entries)
    root = config_path.resolve().parent
    accounts = {}
    reports = {}
    for entry in entries:
        venue = entry["venue"].strip().casefold()
        if venue not in CLIENTS or not entry["run_live"]:
            continue
        if "account_id" in entry:
            raise ValueError("Remove account_id from the live configuration")
        settings = next(value for key, value in entry.items() if key.casefold() == venue)
        paths = [settings["path"]]
        if venue == "binance" and "migrate_from" in settings:
            paths.append(settings["migrate_from"])
        for path in paths:
            directory = (root / path).resolve()
            account = resolve_crypto_account_id(venue, directory)
            source = accounts.setdefault((venue, account), Source(venue, account, directory))
            if source.directory != directory:
                raise ValueError(f"Conflicting credential paths for {venue} account {account}")
            if getattr(CLIENTS[venue], "requires_symbols", False):
                report = (root / entry["config_path"]).resolve()
                if report not in reports:
                    reports[report] = {}
                    with report.open(encoding="utf-8") as handle:
                        for line in handle:
                            if line.strip():
                                params = json.loads(line)["params"]
                                reports[report][params["hash"]] = params["common"]["symbol"]
                source.symbols.add(reports[report][entry["hash"]].upper())
    return list(accounts.values())


def save_rows(db, source, records):
    db.executemany(
        """INSERT INTO archive VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
           ON CONFLICT(venue, account_id, stream, record_id) DO UPDATE SET
             updated_ms=excluded.updated_ms, symbol=excluded.symbol,
             order_id=excluded.order_id, client_order_id=excluded.client_order_id,
             payload=excluded.payload
           WHERE excluded.updated_ms >= archive.updated_ms AND excluded.payload != archive.payload""",
        ((source.account, r.stream, r.record_id, r.created_ms, r.updated_ms or r.created_ms,
          r.symbol, r.order_id, r.client_order_id, encode(r.payload), source.venue) for r in records),
    )


def sync_stream(db, client, source, stream, now, overlap_days):
    key = (source.venue, source.account, stream)
    # Binance allAlgoOrders filters by update time, including orders created before the window.
    use_update_time = source.venue == "binance" and stream == "conditional_orders"
    checkpoint = db.execute(
        "SELECT through_ms FROM checkpoints WHERE venue=? AND account_id=? AND stream=?", key,
    ).fetchone()
    floor = time.time_ns() // 1_000_000 - 90 * DAY_MS + 120_000
    covered = checkpoint[0] if checkpoint else None
    left = max(floor, covered + 1 - overlap_days * DAY_MS) if checkpoint else floor
    total = 0
    while left <= now:
        right = min(now, left + 6 * DAY_MS - 1)
        records = list(client.records(stream, left, right))
        for record in records:
            timestamp = record.updated_ms if use_update_time else record.created_ms
            if record.stream != stream or timestamp is None or not left <= timestamp <= right:
                raise ValueError(f"Unexpected {stream} record outside the requested window")
        with db:
            save_rows(db, source, records)
            if covered is not None and left == floor and covered + 1 < floor:
                db.execute("INSERT OR IGNORE INTO coverage_gaps VALUES (?, ?, ?, ?, ?)",
                           (*key, covered + 1, floor))
            db.execute(
                """INSERT INTO checkpoints VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(venue, account_id, stream) DO UPDATE SET
                   through_ms=max(checkpoints.through_ms, excluded.through_ms)""",
                (*key, left, right),
            )
        total += len(records)
        left = right + 1
    return total


def sync_account(database, source, snapshots_only, overlap_days):
    counts, errors = {}, []
    with requests.Session() as session, closing(connect(database)) as db:
        client = source.client(session)
        for stream in ("equity", "positions"):
            try:
                record = client.snapshot(stream)
                with db:
                    save_rows(db, source, [record])
                counts[stream] = 1
            except SYNC_ERRORS as exc:
                errors.append(f"{stream}: {exc}")
        if not snapshots_only:
            now = time.time_ns() // 1_000_000
            for stream in STREAMS:
                try:
                    counts[stream] = sync_stream(db, client, source, stream, now, overlap_days)
                except SYNC_ERRORS as exc:
                    errors.append(f"{stream}: {exc}")
    return counts, errors


def sync_archive(database, accounts, trace_dir=None, snapshots_only=False, overlap_days=1):
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(database)) as db:
        initialize_history(db)
        failed = False
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [(s, pool.submit(sync_account, database, s, snapshots_only, overlap_days)) for s in accounts]
            for source, job in jobs:
                try:
                    counts, errors = job.result()
                except SYNC_ERRORS as exc:
                    counts, errors = {}, [str(exc)]
                print(source.venue, source.account, counts, errors, flush=True)
                failed |= bool(errors)
        if trace_dir is not None and not snapshots_only:
            print("New local trace rows:", import_traces(db, trace_dir))
        assign_records(db)
        gaps = db.execute("SELECT COUNT(*) FROM coverage_gaps").fetchone()[0]
        if gaps:
            print(f"Retention gaps recorded in coverage_gaps: {gaps}")
        return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--snapshots-only", action="store_true")
    parser.add_argument("--overlap-days", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.overlap_days <= 90:
        parser.error("--overlap-days must be between 0 and 90")
    os.umask(0o077)
    return sync_archive(args.db, configured_accounts(args.config), args.trace_dir,
                        args.snapshots_only, args.overlap_days)


if __name__ == "__main__":
    raise SystemExit(main())
