"""Preflight a Bitget to Binance handoff and optionally commit the local ledger only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import time
import shutil

import requests

from trade.account.ledger import number, ZERO
from trade.account.migration import prepare, apply
from trade.recording.archive import configured_accounts
from trade.recording.history import initialize_history
from trade.recording.persistent_output import OutputLease
from trade.runner.initial_state import read_initial_state
from trade.runner.live_runner import load_live_runner_configuration


def inspect_source(source):
    with requests.Session() as session:
        client = source.client(session)
        if any(number(p["quantity"]) for p in client.snapshot("positions").payload["records"]):
            raise ValueError("Open source position")
        for params in ({}, {"planType": "profit_loss"}, {"planType": "normal_plan"}, {"planType": "track_plan"}):
            endpoint = "order/orders-plan-pending" if params else "order/orders-pending"
            if client.get(endpoint, **params)["data"]["entrustedList"]:
                raise ValueError("Working source order")
        (asset,) = client.snapshot("equity").payload["records"]
        if number(asset["unrealized_pnl"]):
            raise ValueError("Source has unrealized PnL")
        return number(asset["balance"])


def inspect_target(target):
    with requests.Session() as session:
        client = target.client(session)
        account = client.get("v2/account")
        if not account["canTrade"] or not client.get("v1/positionSide/dual")["dualSidePosition"]:
            raise ValueError("Trading permission or hedge mode missing")
        if any(number(p["positionAmt"]) for p in client.get("v3/positionRisk")):
            raise ValueError("Destination must be flat for handoff")
        if client.get("v1/openOrders") or client.get("v1/openAlgoOrders"):
            raise ValueError("Destination has pending orders")
        (coin,) = [a for a in account["assets"] if a["asset"] == "USDT"]
        limits = {r["symbol"]: r for r in client.get("v1/exchangeInfo")["symbols"] if r["status"] == "TRADING"}
        settings = {r["symbol"]: r for r in client.get("v1/symbolConfig") if r["symbol"] in limits}
        return number(coin["walletBalance"]), number(coin["availableBalance"]), settings


def run(args):
    old = load_live_runner_configuration(str(args.source))
    new = load_live_runner_configuration(str(args.target))
    if old.runner_id != new.runner_id or old.output_dir != new.output_dir:
        raise ValueError("Keep the runner identity and directory")
    root = Path(new.output_dir)
    source_specs = {s.strategy_id: s for s in old.strategies if s.venue_config.venue == "bitget"}
    specs = {s.strategy_id: s for s in new.strategies if s.venue_config.venue == "binance"}
    if not specs or specs.keys() != source_specs.keys():
        raise ValueError("Strategy ID sets differ")
    sources = {s.account: s for s in configured_accounts(args.source)}
    (target,) = configured_accounts(args.target)
    if target.venue != "binance" or len(sources) != len(specs):
        raise ValueError("Expected dedicated Bitget sources and one Binance target")
    initial = read_initial_state(root / "initial.json")
    dest = (target.venue, target.account)
    report = args.report
    report.mkdir(parents=True, exist_ok=True)
    with (
        OutputLease(root),
        closing(sqlite3.connect((root / "history.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)) as original,
    ):
        with closing(sqlite3.connect(":memory:")) as db:
            original.backup(db)
            initialize_history(db)
            rows = []
            items = []
            errors = []
            with ThreadPoolExecutor(max_workers=4) as pool:
                jobs = {key: pool.submit(inspect_source, s) for key, s in sources.items()}
                try:
                    wallet, available, settings = inspect_target(target)
                except Exception as exc:
                    wallet = available = ZERO
                    settings = {}
                    errors.append(
                        f"Destination check failed: {type(exc).__name__} {exc}"
                        if isinstance(exc, ValueError)
                        else f"Destination check failed: {type(exc).__name__}"
                    )
                for sid, spec in specs.items():
                    previous = source_specs[sid]
                    symbol = spec.base_define.symbol.upper()
                    alerts = []
                    row = dict(
                        strategy_id=sid,
                        symbol=symbol,
                        initial_usdt=initial.get(sid, {}).get("initial_balance"),
                        latest_usdt=None,
                        required_usdt=None,
                        source_live_usdt=None,
                        as_of_utc=None,
                        configured_leverage=spec.broker_config.leverage,
                        exchange_leverage=settings.get(symbol, {}).get("leverage"),
                        status="OK",
                        issues="",
                    )
                    try:
                        if (
                            previous.base_define.symbol.upper() != symbol
                            or spec.hash_id != previous.hash_id
                            or spec.hash_id != initial[sid]["strategy_hash"]
                        ):
                            raise ValueError("Strategy symbol or model changed")
                        if spec.account_id != target.account or spec.capital_transfers:
                            raise ValueError("Unexpected destination or pending internal transfer")
                        item = prepare(db, sid, symbol, ("bitget", previous.account_id), dest, initial[sid])
                        row.update(
                            latest_usdt=str(item.balance),
                            required_usdt=str(item.balance),
                            as_of_utc=datetime.fromtimestamp(item.through / 1000, timezone.utc).isoformat(),
                        )
                        items.append(item)
                        live = jobs[previous.account_id].result()
                        row["source_live_usdt"] = str(live)
                        if not item.migrated and live != item.balance:
                            raise ValueError("Balance changed since source archive")
                        if not item.migrated and time.time() * 1000 - item.through > 3600000:
                            raise ValueError("Refresh the source archive before migration")
                        if symbol not in settings:
                            raise ValueError("Missing tradable contract")
                        if number(row["exchange_leverage"]) != number(row["configured_leverage"]):
                            alerts.append("Leverage mismatch")
                            row["status"] = "WARNING"
                    except Exception as exc:
                        row["status"] = "BLOCKED"
                        alerts.append(str(exc) if isinstance(exc, (ValueError, KeyError)) else type(exc).__name__)
                        errors.append(sid)
                    row["issues"] = " | ".join(alerts)
                    rows.append(row)
            required = sum((i.balance for i in items), ZERO)
            if required > min(wallet, available):
                errors.append("Insufficient destination capital")
            summary = dict(
                checked_at_utc=datetime.now(timezone.utc).isoformat(),
                strategies=len(rows),
                initial_usdt=str(sum(i.initial for i in items)),
                required_usdt=str(required),
                target_wallet_usdt=str(wallet),
                target_available_usdt=str(available),
                remaining_usdt=str(min(wallet, available) - required),
                errors=errors,
                warnings=sum(r["status"] == "WARNING" for r in rows),
                applied=False,
            )
            if not errors and not all(i.migrated for i in items):
                with requests.Session() as session:
                    client = target.client(session)
                    since = min(i.through for i in items) + 1
                    end = int(time.time() * 1000)
                    if any(client.records("fills", since, end)):
                        errors.append("Unowned Binance fills since the source checkpoints")
                    if any(r.payload["kind"] != "transfer" for r in client.records("bills", since, end)):
                        errors.append("Unexplained Binance activity since the source checkpoints")
            if not errors:
                db.execute("BEGIN IMMEDIATE")
                apply(db, items, min(wallet, available))
                db.commit()
                if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                    raise ValueError("Migration copy integrity failed")
                if args.apply and not all(i.migrated for i in items):
                    backup = report / "before.sqlite3"
                    if backup.exists():
                        raise FileExistsError(backup)
                    for name in ("initial.json", "strategy_curves.json", "portfolio_performance.json"):
                        if (root / name).is_file():
                            shutil.copy2(root / name, report / name)
                    with closing(sqlite3.connect(backup)) as saved:
                        original.backup(saved)
                        if saved.execute("PRAGMA quick_check").fetchone() != ("ok",):
                            raise ValueError("Invalid pre-migration backup")
                    with closing(sqlite3.connect(root / "history.sqlite3")) as live_db, live_db:
                        initialize_history(live_db)
                        live_db.execute("BEGIN IMMEDIATE")
                        apply(live_db, items, min(wallet, available))
                    summary["applied"] = True
                summary["already_migrated"] = all(i.migrated for i in items)
            with (report / "strategies.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            (report / "preflight.json").write_text(json.dumps(dict(summary=summary, rows=rows), indent=2))
            print(summary)
            return int(bool(errors))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "target", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Commit local logical balances and account routes")
    raise SystemExit(run(parser.parse_args()))
