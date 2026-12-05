"""Build cached portfolio details from the account bills and fills archive."""

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import sqlite3
from pathlib import Path
from tempfile import NamedTemporaryFile

from trade.recording.report_bitget import (
    TRADING_BILLS, bill_amount, bill_checkpoints, complete_bill_dates, day_stamp, report, risk_metrics,
)


DETAILS_REPORT_NAME = "portfolio_performance.json"
UTC = timezone.utc
DAY = timedelta(days=1)
ZERO = Decimal(0)


def latest_portfolio_report(root):
    return max(
        root.glob(f"*/bitget_performance/{DETAILS_REPORT_NAME}"),
        key=lambda path: path.stat().st_mtime_ns,
        default=None,
    )


def _day(ms):
    return datetime.fromtimestamp(ms / 1000, UTC).date()


def _win_rate(profits):
    return sum(value > 0 for value in profits) / len(profits) if profits else None


def _settled_performance(rows, cutoff):
    series = []
    returns = []
    peak = 1.0
    peak_day = rows[0][0] - DAY
    longest = None
    underwater = False
    for day, _, nav, daily_return, drawdown in rows:
        if day >= cutoff:
            break
        recovered = nav >= peak
        if underwater or not recovered:
            days = (day - peak_day).days
            if longest is None or days >= longest["days"]:
                longest = {"days": days, "recovered": recovered}
        if recovered:
            peak, peak_day = nav, day
        underwater = not recovered
        returns.append(daily_return)
        series.append({"date": day.isoformat(), "return": nav - 1, "drawdown": drawdown})
    if not series:
        return series, None
    nav_growth = series[-1]["return"]
    max_drawdown = -min(row["drawdown"] for row in series)
    return series, {
        "start": series[0]["date"], "end": series[-1]["date"], "days": len(series),
        "total_return": nav_growth, "longest_drawdown": longest,
        **risk_metrics(returns, 1 + nav_growth, max_drawdown),
    }


def _calculate(db, accounts, start, right, today, is_idle):
    end = _day(right - 1)
    left = day_stamp(start, UTC)
    rows, _ = report(db, accounts, UTC, start, end, through_ms=right)
    if not is_idle():
        raise InterruptedError
    nav = {day: value for day, _, value, _, _ in rows}
    net_pnl = defaultdict(Decimal)
    fees = pre_fee_pnl = turnover = ZERO
    closes = {}
    for account in accounts:
        if not is_idle():
            raise InterruptedError
        for ms, payload in db.execute(
            """SELECT created_ms, payload FROM archive
               WHERE account_id=? AND stream='bills' AND created_ms>=? AND created_ms<?""",
            (account, left, right),
        ):
            bill = json.loads(payload)
            if bill["coin"] != "USDT" or bill["businessType"] not in TRADING_BILLS:
                continue
            net_pnl[_day(ms)] += bill_amount(bill)
            if bill["businessType"] != "contract_settle_fee":
                fees -= Decimal(bill.get("fee") or "0")
                pre_fee_pnl += Decimal(bill.get("amount") or "0")
        for ms, order_id, payload, direction in db.execute(
            """SELECT f.created_ms, f.order_id, f.payload, json_extract(o.payload, '$.posSide')
               FROM archive f LEFT JOIN archive o
                 ON o.account_id=f.account_id AND o.stream='orders' AND o.record_id=f.order_id
               WHERE f.account_id=? AND f.stream='fills' AND f.created_ms>=? AND f.created_ms<?""",
            (account, left, right),
        ):
            fill = json.loads(payload)
            turnover += Decimal(fill["quoteVolume"])
            if fill["tradeSide"] != "close":
                continue
            if not order_id:
                raise ValueError("Bitget closing fill is missing its order ID")
            key = (account, order_id)
            previous_ms, profit, _ = closes.get(key, (ms, ZERO, direction))
            closes[key] = (max(previous_ms, ms), profit + Decimal(fill["profit"]), direction)

    def return_since(first, last):
        if last < first:
            return None
        opening_nav = nav.get(first - DAY, 1.0)
        return nav[last] / opening_nav - 1 if opening_nav > 0 else None

    def period(label, first):
        first = max(first, start)
        profits = [profit for ms, profit, _ in closes.values() if _day(ms) >= first]
        covered = first <= end
        return {
            "label": label,
            "return": return_since(first, end),
            "profit": float(sum((value for day, value in net_pnl.items() if day >= first), ZERO))
            if covered else None,
            "trades": len(profits) if covered else None,
            "win_rate": _win_rate(profits),
        }

    profits = [profit for _, profit, _ in closes.values()]
    winning_trades = [profit for profit in profits if profit > 0]
    losing_trades = [profit for profit in profits if profit < 0]
    wins = sum(winning_trades, ZERO)
    losses = sum(losing_trades, ZERO)
    monthly = []
    month_start = start.replace(day=1)
    while month_start <= end:
        next_month = (month_start.replace(day=28) + timedelta(days=4)).replace(day=1)
        last = min(end, next_month - DAY)
        monthly.append({
            "month": month_start.isoformat()[:7],
            "partial": month_start < start or right < day_stamp(next_month, UTC),
            "return": return_since(max(month_start, start), last),
        })
        month_start = next_month

    series, metrics = _settled_performance(rows, min(today, _day(right)))
    return {
        "metrics": metrics,
        "account_ids": sorted(accounts),
        "coverage_start": start.isoformat(),
        "period_date": today.isoformat(),
        "as_of": datetime.fromtimestamp(right / 1000, UTC).isoformat(),
        "growth_series": series,
        "periods": [
            period("Today", today),
            period("This Week", today - timedelta(days=today.weekday())),
            period("This Month", today.replace(day=1)),
            period("This Year", today.replace(month=1, day=1)),
            period("All Time", start),
        ],
        "trading": {
            "total_trades": len(profits),
            "win_rate": _win_rate(profits),
            "profit_factor": float(wins / -losses) if losses else None,
            "average_trade": float(sum(profits, ZERO) / len(profits)) if profits else None,
            "average_win": float(wins / len(winning_trades)) if winning_trades else None,
            "average_loss": float(losses / len(losing_trades)) if losing_trades else None,
            "best_trade": float(max(profits)) if profits else None,
            "worst_trade": float(min(profits)) if profits else None,
            "long_win_rate": _win_rate([profit for _, profit, side in closes.values() if side == "long"]),
            "short_win_rate": _win_rate([profit for _, profit, side in closes.values() if side == "short"]),
        },
        "costs": {
            "trading_fees": float(fees),
            "effective_fee_rate": float(fees / turnover) if turnover > 0 else None,
            "fees_to_gross_pnl": float(fees / pre_fee_pnl) if pre_fee_pnl > 0 else None,
        },
        "monthly_returns": monthly,
    }


def publish_portfolio_details(directory, accounts, strategy_start, runner_id, is_idle):
    database = directory / "history.sqlite3"
    if not database.is_file():
        return True
    if not is_idle():
        return False
    db = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        db.set_progress_handler(lambda: int(not is_idle()), 2_000)
        db.execute("BEGIN")
        bills = bill_checkpoints(db, accounts)
        fills = {
            account: (first, last)
            for account, first, last in db.execute(
                "SELECT account_id, covered_from_ms, through_ms FROM checkpoints WHERE stream='fills'",
            )
            if account in accounts
        }
        if fills.keys() != bills.keys():
            return True
        first_bill, _ = complete_bill_dates(bills, UTC)
        first_fill, _ = complete_bill_dates(fills, UTC)
        start = max(strategy_start, first_bill, first_fill)
        right = min(end for _, end in (*bills.values(), *fills.values()))
        today = datetime.now(UTC).date()
        if day_stamp(start, UTC) >= right:
            return True
        for account in accounts:
            if db.execute(
                """SELECT 1 FROM coverage_gaps WHERE account_id=? AND stream='fills'
                   AND from_ms<? AND until_ms>? LIMIT 1""",
                (account, right, day_stamp(start, UTC)),
            ).fetchone():
                raise ValueError("Bitget fill coverage has gaps")
        payload = _calculate(db, accounts, start, right, today, is_idle)
        payload.update(runner_id=runner_id, strategy_start=str(strategy_start), updated_at=datetime.now(UTC).isoformat())
        if not is_idle():
            return False
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                json.dump(payload, handle, allow_nan=False)
                handle.close()
                temporary.replace(directory / DETAILS_REPORT_NAME)
            finally:
                temporary.unlink(missing_ok=True)
        return True
    except InterruptedError:
        return False
    except sqlite3.OperationalError as exc:
        if exc.sqlite_errorcode == sqlite3.SQLITE_INTERRUPT:
            return False
        raise
    finally:
        db.close()
