"""Calculate daily realized NAV and risk metrics from strategy history."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
import json
from math import isfinite, sqrt
from pathlib import Path
import sqlite3
from statistics import mean, stdev
from zoneinfo import ZoneInfo

ZERO = Decimal(0)
TOLERANCE = Decimal("0.00001")
DAY = timedelta(days=1)
TRADING_BILLS = {"trade", "fee", "funding"}


def bill_amount(row):
    return Decimal(row.get("amount") or "0") + Decimal(row.get("fee") or "0")


def strategy_coverage(db, strategy_ids, stream, *, left_ms=None, right_ms=None):
    """Intersect exchange synchronization windows with historical ownership."""
    selected = set(strategy_ids or ())
    if not selected:
        selected = {key for key, in db.execute(
            """SELECT c.strategy_id FROM configured_accounts c LEFT JOIN checkpoints p
               ON p.venue=c.venue AND p.account_id=c.account_id AND p.stream='bills'
               LEFT JOIN logical_accounts l ON l.strategy_id=c.strategy_id
               WHERE c.until_ms IS NULL AND (p.through_ms IS NOT NULL OR l.strategy_id IS NOT NULL)"""
        )}
    windows = {}
    for key, since, until, first, last in db.execute(
        """SELECT c.strategy_id, c.from_ms, c.until_ms,
                  CASE WHEN m.strategy_id IS NULL THEN p.covered_from_ms ELSE c.from_ms END,
                  CASE WHEN m.strategy_id IS NULL THEN p.through_ms
                       ELSE coalesce(c.until_ms-1,l.through_ms) END
           FROM configured_accounts c LEFT JOIN checkpoints p
             ON p.venue=c.venue AND p.account_id=c.account_id AND p.stream=?
           LEFT JOIN account_migrations m ON m.strategy_id=c.strategy_id AND m.cutover_ms=c.from_ms
           LEFT JOIN logical_accounts l ON l.strategy_id=c.strategy_id
           ORDER BY c.from_ms""", (stream,),
    ):
        if key not in selected:
            continue
        if left_ms is not None and until is not None and until <= left_ms:
            continue
        if right_ms is not None and since >= right_ms:
            continue
        if last is not None and last == since - 1 and key in windows:
            continue
        if first is None:
            raise ValueError(f"Missing {stream} coverage for strategy {key}")
        left, right = max(since, first), min(until, last) if until is not None else last
        if right < left:
            raise ValueError(f"No {stream} coverage for strategy {key}")
        if key in windows:
            start, previous = windows[key]
            if left > previous + 1:
                raise ValueError(f"Discontinuous {stream} coverage for strategy {key}")
            left = start
        windows[key] = left, right
    if not selected or windows.keys() != selected:
        raise ValueError(f"Missing {stream} coverage for selected strategies")
    return windows


def check_coverage(db, strategy_id, stream, left, right):
    if db.execute(
        """SELECT 1 FROM configured_accounts c JOIN coverage_gaps g ON g.venue=c.venue AND g.account_id=c.account_id
           WHERE c.strategy_id=? AND g.stream=?
             AND g.from_ms<min(?,coalesce(c.until_ms,?)) AND g.until_ms>max(?,c.from_ms) LIMIT 1""",
        (strategy_id, stream, right, right, left),
    ).fetchone():
        raise ValueError(f"{stream} coverage gap for strategy {strategy_id}")
    if db.execute("SELECT 1 FROM logical_accounts WHERE strategy_id=?", (strategy_id,)).fetchone():
        return
    if db.execute(
        """SELECT 1 FROM configured_accounts c JOIN configured_accounts other
             ON c.venue=other.venue AND c.account_id=other.account_id
            AND other.strategy_id!=c.strategy_id
           WHERE c.strategy_id=?
             AND max(c.from_ms,other.from_ms,?)<min(coalesce(c.until_ms,?),coalesce(other.until_ms,?),?)
           LIMIT 1""", (strategy_id, left, right, right, right),
    ).fetchone():
        raise ValueError(f"Shared account has no independent bill balance for strategy {strategy_id}")


def day_stamp(day, zone):
    return int(datetime.combine(day, time.min, zone).timestamp() * 1000)


def complete_bill_dates(coverage, zone):
    first_ms = max(row[0] for row in coverage.values())
    first = datetime.fromtimestamp(first_ms / 1000, zone).date()
    if day_stamp(first, zone) < first_ms:
        first += DAY
    last_ms = min(row[1] for row in coverage.values())
    last = datetime.fromtimestamp(last_ms / 1000, zone).date() - DAY
    return first, last


def risk_metrics(returns, nav, drawdown, *, days=None):
    days = len(returns) if days is None else days
    try:
        annual = nav ** (365 / days) - 1 if days else None
    except OverflowError:
        annual = None
    volatility = stdev(returns) if len(returns) > 1 else 0
    calmar = annual / drawdown if drawdown and annual is not None else None
    return {
        "annualized_return": annual,
        "sharpe_zero_risk_free": mean(returns) * sqrt(365) / volatility if volatility else None,
        "daily_max_drawdown": drawdown,
        "calmar": calmar if calmar is not None and isfinite(calmar) else None,
    }


def wallet_before(db, key, venue, account, at, start, end):
    """Anchor cash on a known ledger balance or a wallet snapshot in the same period."""
    params = (key, venue, account, start, end)
    for condition, direction in ((">=", "ASC"), ("<", "DESC")):
        row = db.execute(
            f"""SELECT payload FROM archive WHERE strategy_id=? AND venue=? AND account_id=?
                AND stream='bills' AND created_ms>=? AND created_ms<?
                AND json_extract(payload,'$.asset')='USDT'
                AND json_extract(payload,'$.balance') IS NOT NULL AND created_ms{condition}?
                ORDER BY created_ms {direction}, length(record_id) {direction}, record_id {direction} LIMIT 1""",
            (*params, at),
        ).fetchone()
        if row:
            item = json.loads(row[0])
            return Decimal(item["balance"]) - (bill_amount(item) if direction == "ASC" else ZERO)
    snapshot = db.execute(
        """SELECT created_ms, json_extract(payload,'$.records[0].balance') FROM archive
           WHERE strategy_id=? AND venue=? AND account_id=? AND stream='equity'
             AND created_ms>=? AND created_ms<? ORDER BY created_ms DESC LIMIT 1""", params,
    ).fetchone()
    if not snapshot or snapshot[1] is None:
        raise ValueError(f"No wallet balance for strategy {key}")
    stamp, balance = snapshot
    left, right = sorted((stamp + 1, at))
    check_coverage(db, key, "bills", left, right)
    delta = sum((bill_amount(json.loads(row)) for row, in db.execute(
        """SELECT payload FROM archive WHERE strategy_id=? AND venue=? AND account_id=?
           AND stream='bills' AND created_ms>=? AND created_ms<? AND json_extract(payload,'$.asset')='USDT'""",
        (key, venue, account, left, right),
    )), ZERO)
    return Decimal(balance) + (delta if stamp < at else -delta)


def rebate_timings(db, strategy_id, *, released_since=0):
    """Return fill time, cash release time and the exact booked USDT credit."""
    for trade, release, fee in db.execute(
        """SELECT f.created_ms, r.created_ms, r.fee
           FROM strategy_ledger r
           LEFT JOIN archive b ON b.venue='binance' AND b.stream='bills'
             AND b.account_id=substr(r.record_id,1,instr(r.record_id,':')-1)
             AND b.record_id=substr(r.record_id,instr(r.record_id,':')+1)
           LEFT JOIN archive f ON f.venue=b.venue AND f.account_id=b.account_id
             AND f.stream='fills' AND f.strategy_id=r.strategy_id AND f.symbol=b.symbol
             AND f.record_id=b.symbol || ':' || json_extract(b.payload,'$.trade_id')
           WHERE r.strategy_id=? AND r.stream='rebates' AND r.created_ms>=?""",
        (strategy_id, released_since),
    ):
        if trade is None:
            raise ValueError(f"Missing fill for released rebate on {strategy_id} at {release}")
        yield trade, release, Decimal(fee)


def performance_entries(db, strategy_id, left, right):
    """Recognize released rebates with their fills, including across report boundaries."""
    yield from db.execute(
        """SELECT created_ms,profit,fee,funding,transfer FROM strategy_ledger
           WHERE strategy_id=? AND stream!='rebates' AND created_ms>=? AND created_ms<?""",
        (strategy_id, left, right),
    )
    for trade, _, credit in rebate_timings(db, strategy_id):
        if left <= trade < right:
            yield trade, ZERO, credit, ZERO, ZERO


def daily_valuations(db, strategy_id, start, stop):
    """Restate daily equity and NAV without changing observed cash or trading units."""
    rebates = list(rebate_timings(db, strategy_id))
    trades = sorted((trade, amount) for trade, _, amount in rebates)
    releases = sorted((release, amount) for _, release, amount in rebates)
    earned = paid = ZERO
    i = j = 0
    for day, raw in db.execute(
        """SELECT day,payload FROM utc_daily_equity
           WHERE strategy_id=? AND day>=? AND day<? ORDER BY day""",
        (strategy_id, str(start), str(stop)),
    ):
        day = date.fromisoformat(day)
        snapshot = json.loads(raw)
        equity = Decimal(str(snapshot["equity"]))
        nav = Decimal(str(snapshot["nav"])) if "nav" in snapshot else None
        if rebates:
            boundary = day_stamp(day + DAY, UTC)
            observed = round(datetime.fromisoformat(snapshot["as_of"]).timestamp() * 1000)
            while i < len(trades) and trades[i][0] < boundary:
                earned += trades[i][1]
                i += 1
            # A midnight observation can already include releases after the UTC boundary.
            while j < len(releases) and releases[j][0] <= observed:
                paid += releases[j][1]
                j += 1
            adjustment = earned - paid
            if adjustment and nav is not None:
                units = Decimal(snapshot["units"]) if "units" in snapshot else equity / nav
                nav += adjustment / units
            equity += adjustment
        yield day, equity, nav


def portfolio_events(db, coverage, left, right):
    """Collect opening capital, ledger changes and external cash flows."""
    opening = ZERO
    events = defaultdict(lambda: [ZERO, ZERO])
    for key in coverage:
        check_coverage(db, key, "bills", left, right)
        logical = db.execute("SELECT initial,through_ms FROM logical_accounts WHERE strategy_id=?", (key,)).fetchone()
        move = db.execute("SELECT min(cutover_ms) FROM account_migrations WHERE strategy_id=?", (key,)).fetchone()[0]
        if logical and (move is None or right > move):
            if logical[1] + 1 < right:
                raise ValueError(f"Logical ledger is incomplete for {key}")
            opening += Decimal(logical[0])
            for created, profit, fee, funding, transfer in performance_entries(db, key, 0, right):
                delta = sum(map(Decimal, (profit, fee, funding, transfer)))
                if created < left:
                    opening += delta
                else:
                    events[created][0] += delta
                    events[created][1] += Decimal(transfer)
            continue
        balance = None
        for venue, account, since, until in db.execute(
            """SELECT c.venue, c.account_id, max(c.from_ms,p.covered_from_ms),
                      min(coalesce(c.until_ms,p.through_ms+1),p.through_ms+1)
               FROM configured_accounts c JOIN checkpoints p
                 ON p.venue=c.venue AND p.account_id=c.account_id AND p.stream='bills'
               WHERE c.strategy_id=? AND c.from_ms<? AND coalesce(c.until_ms,?)>? ORDER BY c.from_ms""",
            (key, right, right, left),
        ):
            begin, stop = max(left, since), min(right, until)
            if begin >= stop:
                continue
            anchor = wallet_before(db, key, venue, account, begin, since, until)
            if balance is None:
                opening += anchor
            else:
                adjustment = anchor - balance
                events[begin][0] += adjustment
                events[begin][1] += adjustment
            balance = anchor
            for created, payload in db.execute(
                """SELECT created_ms, payload FROM archive
                   WHERE strategy_id=? AND venue=? AND account_id=? AND stream='bills'
                     AND created_ms>=? AND created_ms<? AND json_extract(payload,'$.asset')='USDT'
                   ORDER BY created_ms, length(record_id), record_id""",
                (key, venue, account, begin, stop),
            ):
                item = json.loads(payload)
                delta = bill_amount(item)
                balance += delta
                if item["balance"] is not None and abs(Decimal(item["balance"]) - balance) > TOLERANCE:
                    raise ValueError(f"Bill balances do not reconcile for {key} at {created}")
                if item["balance"] is not None:
                    balance = Decimal(item["balance"])
                events[created][0] += delta
                if item["kind"] == "transfer":
                    events[created][1] += delta
                elif item["kind"] not in TRADING_BILLS:
                    raise ValueError(f"Unclassified bill for {key} at {created}")
        if balance is None:
            raise ValueError(f"No covered source for {key}")

    return opening, events


def report(db, strategy_ids, zone, requested_start, requested_end, *, through_ms=None):
    coverage = strategy_coverage(
        db, strategy_ids, "bills",
        left_ms=day_stamp(requested_start, zone) if requested_start else None,
        right_ms=day_stamp(requested_end + DAY, zone) if requested_end else None,
    )
    first, last = complete_bill_dates(coverage, zone)
    start, end = requested_start or first, requested_end or last
    complete_right = day_stamp(end + DAY, zone)
    right = complete_right if through_ms is None else through_ms
    if (
        start < first or start > end or right <= day_stamp(end, zone)
        or right > complete_right or right > min(row[1] for row in coverage.values())
    ):
        raise ValueError(f"Use complete dates within {first} through {last}")

    left = day_stamp(start, zone)
    opening, events = portfolio_events(db, coverage, left, right)
    nav = event_peak = daily_peak = Decimal(1)
    balance = opening
    event_drawdown = ZERO
    flows = ZERO
    daily = {}
    for created, (delta, flow) in sorted(events.items()):
        capital = balance + flow
        if capital > TOLERANCE:
            nav *= 1 + (delta - flow) / capital
        elif abs(delta - flow) > TOLERANCE or capital < -TOLERANCE:
            raise ValueError(f"Cannot calculate return with nonpositive capital at {created}")
        balance += delta
        flows += flow
        event_peak = max(event_peak, nav)
        event_drawdown = max(event_drawdown, 1 - nav / event_peak)
        daily[datetime.fromtimestamp(created / 1000, zone).date()] = (balance, nav)

    rows = []
    returns = []
    balance, nav = opening, Decimal(1)
    for offset in range((end - start).days + 1):
        day = start + offset * DAY
        close, current_nav = daily.get(day, (balance, nav))
        daily_peak = max(daily_peak, current_nav)
        ret = float(current_nav / nav - 1)
        if balance > TOLERANCE or close > TOLERANCE:
            returns.append(ret)
        rows.append((day, close, float(current_nav), ret, float(current_nav / daily_peak - 1)))
        balance, nav = close, current_nav
    drawdown = -min(row[4] for row in rows)
    return rows, {
        "start": str(start), "end": str(end), "timezone": str(zone),
        "strategy_ids": sorted(coverage), "funded_days": len(returns),
        "basis": "USDT realized NAV, external transfers adjusted",
        "opening_balance": float(opening), "closing_balance": float(balance),
        "net_transfers": float(flows), "total_return": float(nav - 1),
        **risk_metrics(returns, float(nav), drawdown),
        "bill_event_max_drawdown": float(event_drawdown),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--strategy-id", action="append")
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--timezone", default="Asia/Shanghai")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    try:
        with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
            db.execute("BEGIN")
            rows, metrics = report(db, args.strategy_id, ZoneInfo(args.timezone), args.start, args.end)
    except (ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("date", "closing_balance_usdt", "nav", "daily_return", "drawdown"))
            writer.writerows(rows)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
