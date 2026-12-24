"""Atomic handoff of settled strategies between crypto execution routes."""

from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from decimal import Decimal
import json

from trade.account.ledger import ZERO, TOLERANCE, number
from trade.recording.history_records import STREAMS


@dataclass
class Handoff:
    strategy_id: str
    symbol: str
    source: tuple[str, str]
    target: tuple[str, str]
    initial: Decimal
    started: int
    balance: Decimal = ZERO
    units: Decimal = ZERO
    through: int = 0
    entries: list = field(default_factory=list)
    migrated: bool = False


def prepare(db, sid, symbol, source, target, baseline):
    """Resolve the owner by stable ID. Account coordinates only constrain the source period."""
    item = Handoff(
        sid,
        symbol,
        source,
        target,
        number(baseline["initial_balance"]),
        int(datetime.fromisoformat(baseline["start_time"]).timestamp() * 1000),
    )
    row = db.execute(
        """SELECT venue,account_id,from_ms FROM configured_accounts
                        WHERE strategy_id=? AND until_ms IS NULL""",
        (sid,),
    ).fetchone()
    if not row or row[:2] not in (source, target) or source == target:
        raise ValueError("Unexpected active source")
    if db.execute("SELECT 1 FROM order_ownership WHERE strategy_id=? AND status!='done'", (sid,)).fetchone():
        raise ValueError("Unsettled order ownership")
    current = db.execute(
        """SELECT venue,account_id,symbol,initial,balance,units,quantity,through_ms
                            FROM logical_accounts WHERE strategy_id=?""",
        (sid,),
    ).fetchone()
    if current:
        if current[:2] != row[:2] or current[2] != symbol or number(current[3]) != item.initial:
            raise ValueError("Conflicting ledger identity or baseline")
        if number(current[6]):
            raise ValueError("Logical position still open")
        item.balance, item.units, item.through = number(current[4]), number(current[5]), current[7]
        item.migrated = current[:2] == target
        if item.migrated:
            previous = db.execute(
                """SELECT source_venue,source_account FROM account_migrations
                         WHERE strategy_id=? ORDER BY cutover_ms DESC LIMIT 1""",
                (sid,),
            ).fetchone()
            if previous != source:
                raise ValueError("Destination has no matching migration")
        return item
    if (
        row[:2] != source
        or db.execute(
            """SELECT 1 FROM configured_accounts WHERE venue=? AND account_id=?
               AND strategy_id!=? AND coalesce(until_ms,?)>?""",
            (*source, sid, row[2] + 1, row[2]),
        ).fetchone()
    ):
        raise ValueError("An independent source ledger is required for a shared wallet")
    coverage = dict(db.execute("SELECT stream,through_ms FROM checkpoints WHERE venue=? AND account_id=?", source))
    item.through = min(coverage[s] for s in STREAMS)
    if db.execute(
        "SELECT 1 FROM coverage_gaps WHERE venue=? AND account_id=? AND until_ms>?", (*source, row[2])
    ).fetchone():
        raise ValueError("Source archive coverage gap")

    def snapshot(stream):
        row = db.execute(
            """SELECT created_ms,payload FROM archive WHERE strategy_id=? AND venue=? AND account_id=?
                          AND stream=? ORDER BY created_ms DESC LIMIT 1""",
            (sid, *source, stream),
        ).fetchone()
        if not row or abs(item.through - row[0]) > 60000:
            raise ValueError("Source snapshots and checkpoints differ")
        return json.loads(row[1])["records"]

    if any(number(p["quantity"]) for p in snapshot("positions")):
        raise ValueError("Source has positions")
    (asset,) = snapshot("equity")
    item.balance = number(asset["balance"])
    item.units = item.initial
    if number(asset["unrealized_pnl"]) or item.balance != number(asset["equity"]) or item.balance <= 0:
        raise ValueError("Invalid settled wallet")
    cash = item.initial
    for stream, rid, stamp, raw in db.execute(
        """SELECT stream,record_id,created_ms,payload FROM archive
          WHERE strategy_id=? AND venue=? AND account_id=? AND created_ms BETWEEN ? AND ?
          AND stream IN ('fills','bills') ORDER BY created_ms""",
        (sid, *source, row[2], item.through),
    ):
        data = json.loads(raw)
        fee = profit = funding = ZERO
        if stream == "fills":
            profit = number(data["realized_pnl"])
            for f in data["fees"]:
                if f["asset"] != "USDT" and number(f["amount"]):
                    raise ValueError("Non-USDT fee")
                fee += number(f["amount"])
        elif data["kind"] == "funding":
            funding = number(data["amount"]) + number(data["fee"])
        elif data["kind"] == "unknown":
            raise ValueError("Unknown settlement movement")
        else:
            continue
        cash += profit + fee + funding
        item.entries.append((sid, stream, rid, stamp, str(profit), str(fee), str(funding), "0"))
    delta = item.balance - cash
    if abs(delta) > TOLERANCE:
        raise ValueError(f"Unreconciled source cash difference {delta}")
    if delta:
        item.entries.append((sid, "rounding", str(item.through), item.through, str(delta), "0", "0", "0"))
    return item


def apply(db, items, available, *, incremental=False):
    """Use one caller-owned transaction for the entire allocation and routing change."""
    if not db.in_transaction or not items or len({i.strategy_id for i in items}) != len(items):
        raise ValueError("A unique strategy batch and a write transaction are required")
    if len({i.target for i in items}) != 1 or sum(i.balance for i in items) > available:
        raise ValueError("Destination is ambiguous or underfunded")
    if all(i.migrated for i in items):
        return
    if any(i.migrated for i in items):
        raise ValueError("Partial migration found")
    if not incremental and db.execute("SELECT 1 FROM logical_accounts WHERE venue=? AND account_id=?", items[0].target).fetchone():
        raise ValueError("Destination already has allocations")
    for item in items:
        sid = item.strategy_id
        cut = item.through + 1
        if item.balance <= 0 or item.units <= 0:
            raise ValueError(f"Invalid capital for {sid}")
        closed = db.execute(
            """UPDATE configured_accounts SET until_ms=? WHERE strategy_id=?
                           AND venue=? AND account_id=? AND until_ms IS NULL AND from_ms<?""",
            (cut, sid, *item.source, cut),
        )
        if closed.rowcount != 1:
            raise ValueError(f"Source changed during handoff for {sid}")
        db.execute("INSERT INTO configured_accounts VALUES (?,?,?,?,NULL)", (sid, *item.target, cut))
        db.execute(
            "INSERT INTO account_migrations VALUES (?,?,?,?,?,?,?,?)",
            (sid, cut, *item.source, *item.target, str(item.balance), str(item.units)),
        )
        db.executemany("INSERT INTO strategy_ledger VALUES (?,?,?,?,?,?,?,?)", item.entries)
        db.execute(
            """INSERT OR REPLACE INTO logical_accounts VALUES (?,?,?,?,?,?,?,?,?,'0','0',NULL,?)""",
            (
                sid,
                *item.target,
                item.symbol,
                item.started,
                str(item.initial),
                str(item.balance),
                str(item.balance),
                str(item.units),
                item.through,
            ),
        )
        if incremental:
            continue
        day = datetime.fromtimestamp(item.through / 1000, timezone.utc).date() - timedelta(days=1)
        boundary = int(
            datetime.combine(day + timedelta(days=1), datetime.min.time(), timezone.utc).timestamp() * 1000
        )
        if not db.execute(
            """SELECT 1 FROM archive WHERE venue=? AND account_id=? AND stream IN ('fills','bills')
                          AND created_ms BETWEEN ? AND ?""",
            (*item.source, boundary, item.through),
        ).fetchone():
            payload = dict(
                equity=float(item.balance),
                balance=float(item.balance),
                nav=float(item.balance / item.units),
                as_of=datetime.fromtimestamp(item.through / 1000, timezone.utc).isoformat(),
                source="settled_flat_snapshot",
            )
            db.execute(
                "INSERT OR IGNORE INTO utc_daily_equity VALUES (?,?,?,?,?)",
                (sid, str(day), *item.source, json.dumps(payload)),
            )
