"""Strategy accounting for linear USDT contracts. All amounts are signed decimals."""

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
import json

ZERO = Decimal(0)
TOLERANCE = Decimal("0.00001")

SCHEMA = """
CREATE TABLE IF NOT EXISTS bnb_spot_closes (
    open_ms INTEGER PRIMARY KEY, close_usdt TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bnb_reserve (
    account_id TEXT PRIMARY KEY, last_alert_ms INTEGER NOT NULL DEFAULT 0,
    pending_quote TEXT, last_success_ms INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS bnb_conversions (
    account_id TEXT, quote_id TEXT, created_ms INTEGER, usdt TEXT, bnb TEXT,
    status TEXT, PRIMARY KEY(account_id,quote_id)
);
CREATE TABLE IF NOT EXISTS ledger_versions (
    venue TEXT, account_id TEXT, revision INTEGER, PRIMARY KEY(venue,account_id)
);
CREATE TRIGGER IF NOT EXISTS ledger_insert AFTER INSERT ON archive
WHEN NEW.stream IN ('fills','bills')
BEGIN
    INSERT INTO ledger_versions VALUES (NEW.venue,NEW.account_id,1)
    ON CONFLICT(venue,account_id) DO UPDATE SET revision=revision+1;
END;
CREATE TRIGGER IF NOT EXISTS ledger_update AFTER UPDATE OF payload ON archive
WHEN NEW.stream IN ('fills','bills') AND NEW.payload != OLD.payload
BEGIN
    UPDATE ledger_versions SET revision=revision+1 WHERE venue=NEW.venue AND account_id=NEW.account_id;
END;
CREATE INDEX IF NOT EXISTS archive_client ON archive(venue,account_id,symbol,client_order_id);
CREATE TABLE IF NOT EXISTS binance_handoffs (
    strategy_id TEXT PRIMARY KEY, source_account TEXT NOT NULL, target_account TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS account_migrations (
    strategy_id TEXT, cutover_ms INTEGER, source_venue TEXT, source_account TEXT,
    target_venue TEXT, target_account TEXT, balance TEXT, units TEXT,
    PRIMARY KEY(strategy_id,cutover_ms)
);
CREATE TABLE IF NOT EXISTS opening_snapshots (
    strategy_id TEXT PRIMARY KEY, observed_ms INTEGER NOT NULL, balance TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS logical_accounts (
    strategy_id TEXT PRIMARY KEY, venue TEXT NOT NULL, account_id TEXT NOT NULL,
    symbol TEXT NOT NULL, started_ms INTEGER NOT NULL, initial TEXT NOT NULL,
    balance TEXT NOT NULL, equity TEXT NOT NULL, units TEXT NOT NULL,
    quantity TEXT NOT NULL, cost TEXT NOT NULL, opened_ms INTEGER, through_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS order_ownership (
    venue TEXT, account_id TEXT, symbol TEXT, client_id TEXT, strategy_id TEXT,
    role TEXT, side TEXT, quantity TEXT, created_ms INTEGER, order_id TEXT,
    status TEXT, trigger_price TEXT, stop_pct TEXT, target_pct TEXT,
    PRIMARY KEY(venue,account_id,client_id)
);
CREATE TABLE IF NOT EXISTS strategy_ledger (
    strategy_id TEXT, stream TEXT, record_id TEXT, created_ms INTEGER,
    profit TEXT, fee TEXT, funding TEXT, transfer TEXT,
    PRIMARY KEY(strategy_id,stream,record_id)
);
CREATE INDEX IF NOT EXISTS ledger_time ON strategy_ledger(strategy_id,created_ms);
CREATE UNIQUE INDEX IF NOT EXISTS rebate_release ON strategy_ledger(record_id) WHERE stream='rebates';
CREATE VIEW IF NOT EXISTS pending_bnb_rebates AS
SELECT b.account_id, b.account_id || ':' || b.record_id AS record_id, f.strategy_id,
       b.created_ms, b.created_ms/60000*60000-60000 AS open_ms,
       json_extract(b.payload,'$.fee') AS bnb, p.close_usdt
FROM archive b
JOIN archive f ON f.venue=b.venue AND f.account_id=b.account_id AND f.stream='fills'
    AND f.symbol=b.symbol AND f.record_id=b.symbol || ':' || json_extract(b.payload,'$.trade_id')
JOIN strategy_ledger l ON l.strategy_id=f.strategy_id AND l.stream='fills' AND l.record_id=f.record_id
LEFT JOIN bnb_spot_closes p ON p.open_ms=b.created_ms/60000*60000-60000
WHERE b.venue='binance' AND b.stream='bills' AND b.record_id GLOB 'COMMISSION_REBATE:*'
    AND json_extract(b.payload,'$.asset')='BNB'
    AND NOT EXISTS (SELECT 1 FROM strategy_ledger r WHERE r.stream='rebates'
                    AND r.record_id=b.account_id || ':' || b.record_id);
CREATE TABLE IF NOT EXISTS capital_transfers (
    strategy_id TEXT, reference TEXT, created_ms INTEGER, amount TEXT, units TEXT,
    PRIMARY KEY(strategy_id,reference)
);
CREATE TABLE IF NOT EXISTS account_history_coverage (
    venue TEXT, account_id TEXT, through_ms INTEGER NOT NULL,
    PRIMARY KEY(venue,account_id)
);
CREATE TABLE IF NOT EXISTS account_reconciliation (
    venue TEXT, account_id TEXT, observed_ms INTEGER, real_equity TEXT, unallocated TEXT,
    PRIMARY KEY(venue,account_id,observed_ms)
);
"""


def number(value):
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("Non-finite account amount")
    return result


@dataclass
class LogicalAccount:
    strategy_id: str
    symbol: str
    started_ms: int
    initial: Decimal
    balance: Decimal
    units: Decimal
    quantity: Decimal = ZERO
    cost: Decimal = ZERO
    opened_ms: int | None = None
    mark: Decimal = ZERO
    net_transfers: Decimal = ZERO
    pending_fees: tuple = ()

    @property
    def equity(self):
        return self.balance + self.quantity * (self.mark - self.cost)

    @property
    def direction(self):
        return "long" if self.quantity > 0 else "short"

    def fill(self, stamp, payload, side, *, db, record_id, venue):
        size = number(payload["quantity"])
        price = number(payload["price"])
        if size <= 0 or price <= 0 or side not in ("long", "short"):
            raise ValueError("Invalid logical fill")
        quantity = size if side == "long" else -size
        if self.quantity and self.quantity * quantity < 0:
            raise ValueError(f"Unexpected position direction for {self.strategy_id}")
        profit = ZERO
        if payload["effect"] == "open":
            if not self.quantity:
                self.opened_ms = stamp
            self.cost = (self.cost * self.quantity + price * quantity) / (self.quantity + quantity)
            self.quantity += quantity
        elif payload["effect"] == "close" and size <= abs(self.quantity):
            profit = (price - self.cost) * quantity
            self.quantity -= quantity
            if not self.quantity:
                self.cost = ZERO
                self.opened_ms = None
        else:
            raise ValueError(f"Unmatched logical fill for {self.strategy_id} at {stamp}")
        wallet_fee = bnb = ZERO
        for item in payload["fees"]:
            amount = number(item["amount"])
            if item["asset"] == "USDT":
                wallet_fee += amount
            elif venue == "binance" and item["asset"] == "BNB":
                bnb += amount
            elif amount:
                raise ValueError(f"Unsupported commission asset {item['asset']}")
        converted = ZERO
        if bnb:
            minute = stamp - stamp % 60_000 - 60_000
            row = db.execute("SELECT close_usdt FROM bnb_spot_closes WHERE open_ms=?", (minute,)).fetchone()
            if row:
                converted = bnb * number(row[0])
            else:
                # Recreated from the original archive on every replay.
                self.pending_fees += ((record_id, minute, bnb),)
        self.balance += profit + wallet_fee + converted
        return profit, wallet_fee, converted


def allocate_funding(accounts, symbol, amount, direction=None):
    """Use signed quantities for net settlement and absolute shares within a side."""
    held = [
        a for a in accounts if a.symbol == symbol and a.quantity and (not direction or a.direction == direction)
    ]
    total = sum((a.quantity for a in held), ZERO)
    if not total and amount:
        raise ValueError(f"Cannot attribute funding for {symbol} without a settlement direction")
    if total:
        remaining = amount
        for account in held:
            share = remaining if account is held[-1] else amount * account.quantity / total
            remaining -= share
            account.balance += share
            yield account.strategy_id, share


def replay(db, key, accounts, start, end, owners):
    """Rebuild the ledger in exchange time, including late fills from overlapping queries."""
    # Departed strategies still share historical funding with the remaining book.
    # Replay their old positions privately, without writing their settled ledger.
    departed = {}
    for sid, symbol, started, initial, cut, balance in db.execute(
        """SELECT m.strategy_id,l.symbol,l.started_ms,l.initial,m.cutover_ms,m.balance
           FROM account_migrations m JOIN logical_accounts l USING(strategy_id)
           WHERE m.source_venue=? AND m.source_account=? AND m.source_venue='binance'
             AND m.cutover_ms>?""",
        (*key, start),
    ):
        if sid in accounts or sid in departed:
            raise ValueError(f"Overlapping account periods for {sid}")
        departed[sid] = cut, number(balance)
        capital = number(initial)
        accounts[sid] = LogicalAccount(sid, symbol, started, capital, capital, capital)
    rows = db.execute(
        """
        SELECT created_ms,stream,record_id,symbol,order_id,strategy_id,payload
        FROM archive WHERE venue=? AND account_id=? AND stream IN ('fills','bills')
        AND created_ms BETWEEN ? AND ?
        ORDER BY created_ms,stream,length(record_id),record_id
    """,
        (*key, start, end),
    )
    entries = []
    anchors = {}
    cutovers = {}
    for sid, account in accounts.items():
        move = db.execute(
            """SELECT cutover_ms,balance,units FROM account_migrations
            WHERE strategy_id=? AND target_venue=? AND target_account=? ORDER BY cutover_ms DESC LIMIT 1""",
            (sid, *key),
        ).fetchone()
        if move:
            cutovers[sid] = move[0]
            account.balance, account.units = number(move[1]), number(move[2])
            continue
        snapshot = db.execute(
            "SELECT observed_ms,balance FROM opening_snapshots WHERE strategy_id=?", (sid,)
        ).fetchone()
        if snapshot:
            anchors[sid] = snapshot[0], number(snapshot[1])
    historical = defaultdict(Decimal)
    for stamp, stream, rid, symbol, oid, owner, raw in rows:
        data = json.loads(raw)
        if stream == "bills":
            if data["asset"] != "USDT":
                continue
            if data["kind"] == "unknown" and number(data["amount"]) + number(data["fee"]):
                raise ValueError(f"Unclassified USDT movement {rid} on {key}")
            if data["kind"] != "funding":
                continue
            amount = number(data["amount"]) + number(data["fee"])
            for sid, share in allocate_funding(accounts.values(), symbol, amount, data.get("direction")):
                entries.append((sid, stream, rid, stamp, "0", "0", str(share), "0"))
            continue
        identity = owners.get((symbol, oid))
        if identity:
            owner, direction, role = identity
            data["effect"] = "open" if role == "open" else "close"
        else:
            direction = "long" if (data["side"] == "buy") == (data["effect"] == "open") else "short"
        account = accounts.get(owner)
        if owner in departed and stamp >= departed[owner][0]:
            raise ValueError(f"Fill after account handoff for {owner}")
        if not account or account.symbol != symbol or stamp < max(account.started_ms, cutovers.get(owner, 0)):
            raise ValueError(f"Unattributed fill {rid} on {key}")
        profit, wallet_fee, converted = account.fill(
            stamp, data, direction, db=db, record_id=rid, venue=key[0]
        )
        fee = wallet_fee + converted
        entries.append((owner, stream, rid, stamp, str(profit), str(fee), "0", "0"))
        if identity:
            db.execute(
                """UPDATE archive SET strategy_id=? WHERE venue=? AND account_id=?
                          AND stream='fills' AND record_id=? AND strategy_id IS NOT ?""",
                (owner, *key, rid, owner),
            )
    # Apply only the difference between the recorded flat balance and reconstructed
    # cash. Keep all earlier fills available for historical reporting.
    for sid, _, _, stamp, profit, fee, funding, _ in entries:
        if sid in anchors and stamp <= anchors[sid][0]:
            historical[sid] += number(profit) + number(fee) + number(funding)
    for sid, (stamp, balance) in anchors.items():
        account = accounts[sid]
        delta = balance - account.initial - historical[sid]
        account.balance += delta
        entries.append((sid, "opening", sid, stamp, str(delta), "0", "0", "0"))
    for account in accounts.values():
        for ref, stamp, amount, units in db.execute(
            "SELECT reference,created_ms,amount,units FROM capital_transfers WHERE strategy_id=?",
            (account.strategy_id,),
        ):
            if account.strategy_id in departed and stamp >= departed[account.strategy_id][0]:
                continue
            account.net_transfers += number(amount)
            if stamp < cutovers.get(account.strategy_id, 0):
                continue
            account.balance += number(amount)
            account.units += number(units)
            entries.append((account.strategy_id, "transfer", ref, stamp, "0", "0", "0", amount))
    # Releases are internal cash decisions. Restore them independently of today's
    # reserve. A destination already includes the source credits in its cutover balance.
    if key[0] == "binance":
        for sid, account in accounts.items():
            for (credit,) in db.execute(
                """SELECT fee FROM strategy_ledger WHERE strategy_id=? AND stream='rebates'
                   AND record_id GLOB ? AND created_ms>=?""",
                (sid, key[1] + ":*", cutovers.get(sid, 0)),
            ):
                account.balance += number(credit)
    for sid, (_, settled) in departed.items():
        previous = accounts.pop(sid)
        if previous.quantity or previous.pending_fees or abs(previous.balance - settled) > TOLERANCE:
            raise ValueError(f"Source history changed after handoff for {sid}")
    entries = [entry for entry in entries if entry[0] not in departed]
    db.executemany(
        "DELETE FROM strategy_ledger WHERE strategy_id=? AND created_ms>=? AND stream!='rebates'",
        [(sid, cutovers.get(sid, 0)) for sid in accounts],
    )
    db.executemany("INSERT INTO strategy_ledger VALUES (?,?,?,?,?,?,?,?)", entries)


class PositionMismatch(ValueError):
    """The exchange and the strategy ledger report different hedge quantities."""


def value_accounts(accounts, positions, wallet):
    """Compare quantities per side and value both books using the same mark prices."""
    actual = defaultdict(Decimal)
    expected = defaultdict(Decimal)
    marks = {}
    equity = number(wallet)
    for p in positions:
        size = number(p["quantity"])
        if not size:
            continue
        key = p["symbol"], p["side"]
        actual[key] += size
        mark = marks[key] = number(p["mark_price"])
        if mark <= 0:
            raise ValueError(f"Missing mark price for {key}")
        equity += size * (mark - number(p["entry_price"])) * (1 if p["side"] == "long" else -1)
    for account in accounts.values():
        if account.quantity:
            key = account.symbol, account.direction
            expected[key] += abs(account.quantity)
            account.mark = marks.get(key, ZERO)
    if expected != actual:
        raise PositionMismatch(f"Position mismatch: logical={dict(expected)}, exchange={dict(actual)}")
    return equity


def transfer(db, account, reference, amount, stamp):
    """Record a named internal transfer once, issuing units at the current NAV."""
    if not isinstance(reference, str) or not reference.strip() or not amount:
        raise ValueError("Invalid logical capital transfer")
    existing = db.execute(
        "SELECT amount FROM capital_transfers WHERE strategy_id=? AND reference=?", (account.strategy_id, reference)
    ).fetchone()
    if existing:
        if number(existing[0]) != amount:
            raise ValueError(f"Transfer {reference} already has a different amount")
        return
    if account.equity + amount < 0 or (account.quantity and account.equity + amount == 0):
        raise ValueError("Cannot withdraw more than available strategy equity")
    if account.units == 0 and account.equity == 0 and amount > 0:
        redemption = db.execute(
            """SELECT amount,units FROM capital_transfers WHERE strategy_id=?
            ORDER BY created_ms DESC,rowid DESC LIMIT 1""",
            (account.strategy_id,),
        ).fetchone()
        if not redemption or number(redemption[1]) >= 0:
            raise ValueError("Missing last redemption price")
        units = amount * number(redemption[1]) / number(redemption[0])
    elif account.equity <= 0 or account.units <= 0:
        raise ValueError("Cannot transfer at nonpositive NAV")
    elif amount == -account.equity:
        units = -account.units
    else:
        units = amount * account.units / account.equity
    account.units += units
    account.balance += amount
    account.net_transfers += amount
    db.execute(
        "INSERT INTO capital_transfers VALUES (?,?,?,?,?)",
        (account.strategy_id, reference, stamp, str(amount), str(units)),
    )
    db.execute(
        "INSERT INTO strategy_ledger VALUES (?,?,?,?,?,?,?,?)",
        (account.strategy_id, "transfer", reference, stamp, "0", "0", "0", str(amount)),
    )
