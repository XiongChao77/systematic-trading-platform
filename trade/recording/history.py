"""Local strategy history and time-bounded ownership of exchange records."""

from contextlib import closing
import csv
from datetime import datetime, timedelta
import hashlib
import io
import json
import math
import sqlite3
import time

from trade.account.ledger import SCHEMA as ACCOUNT_SCHEMA

TRACE_TABLES = ("executions", "orders", "fills", "events")
SCHEMA = """
CREATE TABLE IF NOT EXISTS configured_accounts (
    strategy_id TEXT NOT NULL, venue TEXT NOT NULL, account_id TEXT NOT NULL,
    from_ms INTEGER NOT NULL, until_ms INTEGER,
    PRIMARY KEY (strategy_id, from_ms)
);
CREATE UNIQUE INDEX IF NOT EXISTS active_strategy ON configured_accounts(strategy_id)
    WHERE until_ms IS NULL;
CREATE INDEX IF NOT EXISTS source_period ON configured_accounts(venue, account_id, from_ms);
CREATE TABLE IF NOT EXISTS utc_daily_equity (
    strategy_id TEXT NOT NULL, day TEXT NOT NULL, venue TEXT NOT NULL,
    account_id TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY (strategy_id, day)
);
CREATE TABLE IF NOT EXISTS archive (
    account_id TEXT NOT NULL, stream TEXT NOT NULL, record_id TEXT NOT NULL,
    created_ms INTEGER NOT NULL, updated_ms INTEGER NOT NULL,
    symbol TEXT, order_id TEXT, client_order_id TEXT, payload TEXT NOT NULL,
    venue TEXT NOT NULL, strategy_id TEXT,
    PRIMARY KEY (venue, account_id, stream, record_id)
);
CREATE INDEX IF NOT EXISTS strategy_time ON archive(strategy_id, stream, created_ms);
CREATE INDEX IF NOT EXISTS archive_time ON archive(stream, account_id, created_ms);
CREATE INDEX IF NOT EXISTS archive_order ON archive(venue, account_id, order_id);
CREATE TABLE IF NOT EXISTS checkpoints (
    venue TEXT NOT NULL, account_id TEXT, stream TEXT, covered_from_ms INTEGER NOT NULL,
    through_ms INTEGER NOT NULL, PRIMARY KEY (venue, account_id, stream)
);
CREATE TABLE IF NOT EXISTS coverage_gaps (
    venue TEXT NOT NULL, account_id TEXT, stream TEXT, from_ms INTEGER, until_ms INTEGER,
    PRIMARY KEY (venue, account_id, stream, from_ms, until_ms)
);
CREATE TABLE IF NOT EXISTS local_trace (
    kind TEXT, row_hash TEXT, strategy_id TEXT NOT NULL, venue TEXT NOT NULL, account_id TEXT NOT NULL,
    run_id TEXT NOT NULL, execution_id TEXT NOT NULL, order_id TEXT NOT NULL,
    payload TEXT NOT NULL, PRIMARY KEY (kind, row_hash)
);
CREATE INDEX IF NOT EXISTS trace_execution
    ON local_trace(kind, account_id, run_id, execution_id);
CREATE INDEX IF NOT EXISTS trace_order ON local_trace(venue, account_id, order_id, strategy_id);
CREATE VIEW IF NOT EXISTS fill_analysis AS
SELECT f.strategy_id, f.venue, f.account_id, f.symbol, json_extract(f.payload, '$.trade_id') AS trade_id, f.order_id,
       o.client_order_id, o.created_ms AS exchange_order_created_ms,
       f.created_ms AS fill_ms, f.created_ms - o.created_ms AS order_to_fill_ms,
       json_extract(f.payload, '$.side') AS side,
       json_extract(f.payload, '$.price') AS fill_price,
       json_extract(f.payload, '$.quantity') AS quantity,
       json_extract(f.payload, '$.quote_volume') AS quote_volume,
       json_extract(f.payload, '$.liquidity') AS liquidity,
       json_extract(f.payload, '$.realized_pnl') AS realized_pnl,
       json_extract(f.payload, '$.fees') AS fees,
       f.payload AS raw_fill
FROM archive f
LEFT JOIN archive o ON o.venue = f.venue AND o.stream = 'orders' AND o.account_id = f.account_id
    AND o.order_id = f.order_id AND o.symbol = f.symbol
WHERE f.stream = 'fills';
CREATE VIEW IF NOT EXISTS execution_analysis AS
SELECT strategy_id, venue, account_id, run_id, execution_id,
       json_extract(payload, '$.strategy_symbol') AS symbol,
       json_extract(payload, '$.strategy_hash') AS strategy_hash,
       json_extract(payload, '$.order_role') AS order_role,
       json_extract(payload, '$.status') AS status,
       json_extract(payload, '$.decision_at_utc') AS decision_at_utc,
       json_extract(payload, '$.submitted_at_utc') AS submitted_at_utc,
       json_extract(payload, '$.accepted_at_utc') AS accepted_at_utc,
       json_extract(payload, '$.first_fill_at_utc') AS first_fill_at_utc,
       json_extract(payload, '$.completed_at_utc') AS completed_at_utc,
       json_extract(payload, '$.side') AS side,
       json_extract(payload, '$.requested_quantity') AS requested_quantity,
       json_extract(payload, '$.submitted_quantity') AS submitted_quantity,
       json_extract(payload, '$.filled_quantity') AS filled_quantity,
       json_extract(payload, '$.decision_price') AS decision_price,
       json_extract(payload, '$.arrival_price') AS arrival_price,
       json_extract(payload, '$.fill_vwap') AS fill_vwap,
       json_extract(payload, '$.bid') AS bid,
       json_extract(payload, '$.ask') AS ask,
       CAST(NULLIF(json_extract(payload, '$.decision_slippage_bps'), '') AS REAL)
           AS decision_slippage_bps,
       CAST(NULLIF(json_extract(payload, '$.implementation_shortfall_bps'), '') AS REAL)
           AS implementation_shortfall_bps,
       CAST(NULLIF(json_extract(payload, '$.execution_slippage_vwap_bps'), '') AS REAL)
           AS execution_slippage_vwap_bps,
       CAST(NULLIF(json_extract(payload, '$.execution_slippage_worst_bps'), '') AS REAL)
           AS execution_slippage_worst_bps,
       CAST(NULLIF(json_extract(payload, '$.submit_to_first_fill_ms'), '') AS REAL)
           AS submit_to_first_fill_ms,
       CAST(NULLIF(json_extract(payload, '$.acknowledgement_latency_ms'), '') AS REAL)
           AS acknowledgement_latency_ms,
       payload
FROM local_trace WHERE kind = 'executions';
CREATE VIEW IF NOT EXISTS fill_execution_links AS
SELECT DISTINCT f.strategy_id, f.venue, f.account_id, f.trade_id, f.order_id, t.run_id, t.execution_id
FROM fill_analysis f JOIN local_trace t ON t.strategy_id = f.strategy_id AND t.venue = f.venue AND t.account_id = f.account_id
    AND t.order_id = f.order_id AND json_extract(t.payload,'$.venue_symbol')=f.symbol AND t.kind IN ('orders', 'fills')
WHERE f.order_id != '';
CREATE VIEW IF NOT EXISTS equity_analysis AS
SELECT a.strategy_id, a.venue, a.account_id, a.created_ms AS observed_ms,
       json_extract(asset.value, '$.asset') AS margin_coin,
       json_extract(asset.value, '$.equity') AS equity,
       json_extract(asset.value, '$.unrealized_pnl') AS unrealized_pnl,
       json_extract(asset.value, '$.available') AS available,
       asset.value AS raw_account
FROM archive a JOIN json_each(a.payload, '$.records') asset
WHERE a.stream = 'equity';
"""


def encode(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def connect(path):
    return sqlite3.connect(path, timeout=60)


def import_traces(db, directory):
    counts = {}
    for kind in TRACE_TABLES:
        path = directory / f"{kind}.csv"
        if not path.is_file():
            continue
        # The live writer may append while this runs. Leave an unfinished line for next time.
        raw = path.read_bytes()
        complete = raw[:raw.rfind(b"\n") + 1].decode("utf-8-sig")
        added = db.total_changes
        with db:
            for row in csv.DictReader(io.StringIO(complete, newline="")):
                if None in row or None in row.values():
                    continue
                venue = row["venue"].casefold()
                account = row["trader_login"] if venue == "ctrader" else row["account_id"]
                payload = encode(row)
                digest = hashlib.sha256(payload.encode()).hexdigest()
                db.execute("INSERT OR IGNORE INTO local_trace VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                           (kind, digest, row["strategy_id"], venue, account, row["run_id"], row["execution_id"],
                            row.get("order_id", ""), payload))
        counts[kind] = db.total_changes - added
    return counts


def initialize_history(db):
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(SCHEMA + ACCOUNT_SCHEMA)


def register_sources(directory, sources, now_ms=None):
    """Close previous bindings on a switch. Never reassign older source records."""
    directory.mkdir(parents=True, exist_ok=True)
    now = time.time_ns() // 1_000_000 if now_ms is None else now_ms
    with closing(connect(directory / "history.sqlite3")) as db, db:
        initialize_history(db)
        db.execute("BEGIN IMMEDIATE")
        active = {
            key: (venue, account)
            for key, venue, account in db.execute(
                "SELECT strategy_id, venue, account_id FROM configured_accounts WHERE until_ms IS NULL"
            )
        }
        for key, source in active.items():
            if sources.get(key, ())[:2] != source:
                db.execute(
                    "UPDATE configured_accounts SET until_ms=? WHERE strategy_id=? AND until_ms IS NULL",
                    (now, key),
                )
        for key, (venue, account, started) in sources.items():
            if active.get(key) == (venue, account):
                continue
            prior = db.execute(
                """SELECT 1 FROM configured_accounts
                   WHERE strategy_id=? OR (venue=? AND account_id=? AND until_ms IS NOT NULL) LIMIT 1""",
                (key, venue, account),
            ).fetchone()
            since = now if prior else int(datetime.fromisoformat(started).timestamp() * 1000)
            db.execute("INSERT INTO configured_accounts VALUES (?, ?, ?, ?, NULL)",
                       (key, venue, account, since))


def assign_records(db):
    """Prefer exact order links. Attribute account records only during exclusive use."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""
            UPDATE archive AS a SET strategy_id=o.strategy_id
            FROM order_ownership o WHERE a.venue=o.venue AND a.account_id=o.account_id
              AND a.symbol=o.symbol AND a.strategy_id IS NULL AND a.stream IN ('orders','conditional_orders')
              AND a.client_order_id=o.client_id
        """)
        db.execute("""
            UPDATE archive AS a SET strategy_id=o.strategy_id
            FROM order_ownership o WHERE a.venue=o.venue AND a.account_id=o.account_id
              AND a.symbol=o.symbol AND a.strategy_id IS NULL AND a.stream IN ('orders','fills')
              AND a.order_id=o.order_id AND o.order_id!=''
        """)
        # Some sources publish realized PnL only on the corresponding cash event.
        db.execute("""
            WITH profits AS (
                SELECT venue, account_id, symbol, json_extract(payload,'$.trade_id') AS trade_id,
                       min(json_extract(payload,'$.amount')) AS realized
                FROM archive WHERE stream='bills' AND json_extract(payload,'$.kind')='trade'
                  AND json_extract(payload,'$.trade_id')!=''
                GROUP BY venue, account_id, symbol, trade_id HAVING count(*)=1
            )
            UPDATE archive AS f SET payload=json_set(f.payload,'$.realized_pnl',p.realized)
            FROM profits p WHERE f.stream='fills' AND f.venue=p.venue AND f.account_id=p.account_id
              AND f.symbol=p.symbol AND json_extract(f.payload,'$.trade_id')=p.trade_id
              AND json_extract(f.payload,'$.realized_pnl') IS NULL
        """)
        db.execute("""
            WITH owners AS (
                SELECT venue, account_id, order_id, json_extract(payload, '$.venue_symbol') AS symbol,
                       min(strategy_id) AS owner
                FROM local_trace WHERE order_id != '' AND kind IN ('orders', 'fills', 'events')
                GROUP BY venue, account_id, order_id, symbol HAVING count(DISTINCT strategy_id)=1
            )
            UPDATE archive AS a SET strategy_id=o.owner
            FROM owners o WHERE a.venue=o.venue AND a.account_id=o.account_id
                AND a.order_id=o.order_id AND a.symbol=o.symbol AND a.strategy_id IS NULL
        """)
        db.execute("""
            UPDATE archive AS b SET strategy_id=f.strategy_id
            FROM archive f WHERE b.stream='bills' AND b.strategy_id IS NULL
              AND f.stream='fills' AND f.strategy_id IS NOT NULL
              AND f.venue=b.venue AND f.account_id=b.account_id AND f.symbol=b.symbol
              AND f.record_id=b.symbol || ':' || json_extract(b.payload,'$.trade_id')
        """)
        db.execute("""
            UPDATE archive AS a SET strategy_id=(
                SELECT CASE WHEN count(*)=1 THEN min(strategy_id) END
                FROM configured_accounts c
                WHERE c.venue=a.venue AND c.account_id=a.account_id
                  AND c.from_ms<=a.created_ms AND (c.until_ms IS NULL OR a.created_ms<c.until_ms)
            ) WHERE a.strategy_id IS NULL AND NOT EXISTS (
                SELECT 1 FROM logical_accounts l WHERE l.venue=a.venue AND l.account_id=a.account_id
                  AND a.created_ms >= l.started_ms
            ) AND NOT EXISTS (
                SELECT 1 FROM local_trace t WHERE t.venue=a.venue AND t.account_id=a.account_id
                  AND t.order_id=a.order_id AND t.order_id!='' AND json_extract(t.payload,'$.venue_symbol')=a.symbol
            )
        """)


def save_equity(db, venue, account, boundary, observed, equity):
    """Write one daily observation only when the account has a single owner."""
    if not math.isfinite(equity) or equity < 0:
        raise ValueError("Invalid daily equity")
    if db.execute("SELECT 1 FROM logical_accounts WHERE venue=? AND account_id=?", (venue, account)).fetchone():
        # The account manager writes valuations using the logical cost basis.
        return
    stamp = int(boundary.timestamp() * 1000)
    owners = db.execute(
        """SELECT strategy_id FROM configured_accounts
           WHERE venue=? AND account_id=? AND from_ms<? AND (until_ms IS NULL OR until_ms>=?)""",
        (venue, account, stamp, stamp),
    ).fetchall()
    if len(owners) != 1:
        return
    payload = json.dumps({"valuation_at": boundary.isoformat(), "as_of": observed.isoformat(),
                          "equity": float(equity)}, allow_nan=False)
    db.execute("INSERT OR IGNORE INTO utc_daily_equity VALUES (?, ?, ?, ?, ?)",
               (owners[0][0], str(boundary.date() - timedelta(days=1)), venue, account, payload))
