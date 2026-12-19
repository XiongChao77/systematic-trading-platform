"""One serialized, durable execution and reconciliation domain per exchange account."""

from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone, timedelta
import json
import logging
from pathlib import Path
import threading
import time
import uuid

import requests

from trade.account.bnb import BnbService, spot_close
from trade.account.binance_events import BinanceEvents, RecoveryRequired
from trade.account.orders import reconcile_orders
from trade.account.ledger import (
    LogicalAccount,
    PositionMismatch,
    TOLERANCE,
    ZERO,
    number,
    replay,
    transfer,
    value_accounts,
)
from trade.venue.live.crypto_exchange_venue import SubmissionRejected
from trade.runner.initial_state import read_initial_state
from trade.recording.archive import Source, save_rows
from trade.recording.history import connect, initialize_history, import_traces, assign_records
from trade.recording.history_records import DAY_MS, STREAMS


def now_ms():
    return time.time_ns() // 1_000_000


class CryptoAccountManager:
    def __init__(self, directory, pipelines):
        self.directory = Path(directory)
        self.path = self.directory / "history.sqlite3"
        self.pipelines = {p.spec.strategy_id: p for p in pipelines}
        first = pipelines[0]
        self.logger = first.venue.logger
        if any(
            Path(p.spec.venue_config.path).resolve() != Path(first.spec.venue_config.path).resolve()
            for p in pipelines
        ):
            raise ValueError("Shared accounts require the same credential directory")
        self.key = first.spec.venue_config.venue, first.spec.account_id
        self.source = Source(*self.key, Path(first.spec.venue_config.path), {p.venue.symbol for p in pipelines})
        self.session = requests.Session()
        self.client = self.source.client(self.session)
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.changed = threading.Event()
        self.worker = threading.Thread(target=self._monitor, daemon=True, name=f"ledger-{self.key[1]}")
        self.accounts = {}
        self.venues = {sid: p.venue for sid, p in self.pipelines.items()}
        self.adapters = {v.symbol: v for v in self.venues.values()}
        for venue in self.venues.values():
            venue.account_changed = self.changed
        self.bnb = BnbService(self, first) if self.key[0] == "binance" else None
        self.events = None
        if self.key[0] == "binance" and getattr(first.venue, "_user_stream_enabled", False):
            # Each Binance socket carries the entire wallet. Consume one ordered
            # stream for the ledger, retaining per-strategy execution traces.
            # Avoid attributing wallet-wide diagnostics to the first strategy.
            if isinstance(self.logger, logging.LoggerAdapter):
                self.logger = self.logger.logger
            self.events = BinanceEvents(self)
            first.venue.account_logger = self.logger
            first.venue.account_event = self.events.receive
            self.events.connected = first.venue.user_stream_connected
        self.revision = None
        self.through = 0
        self.pending = set()
        self.prices = {}
        self.updated = None
        self.reconciled = False
        self.baselines = {}
        self.legacy = set()
        self.new = set()

    def startup_leverage_targets(self):
        """Validate shared Binance settings before any exchange writes."""
        if self.key[0] != "binance":
            return []
        targets = {}
        for sid, pipeline in self.pipelines.items():
            symbol = self.venues[sid].symbol
            target = number(pipeline.spec.broker_config.leverage)
            if target < 1 or target != target.to_integral_value():
                raise ValueError(f"Binance leverage must be a positive integer for {sid}: {target}")
            previous = targets.setdefault(symbol, int(target))
            if previous != target:
                raise ValueError(f"Conflicting leverage for {self.key} {symbol}: {previous} vs {target} ({sid})")
        return [(self.adapters[symbol], target) for symbol, target in targets.items()]

    def initialize(self):
        for adapter in self.adapters.values():
            adapter.require_hedge_mode()
        path = self.directory / "initial.json"
        initial = read_initial_state(path)
        stamp = now_ms()
        with closing(connect(self.path)) as db:
            initialize_history(db)
            import_traces(db, self.directory / "execution_traces")
            assign_records(db)
            previous = set()
            through = [stamp]
            for sid, venue, account, symbol, started, capital, last in db.execute(
                "SELECT strategy_id,venue,account_id,symbol,started_ms,initial,through_ms FROM logical_accounts"
            ):
                if (venue, account) != self.key:
                    if sid in self.pipelines:
                        raise ValueError(f"Unsettled account binding for {sid}")
                    continue
                previous.add(sid)
                if sid in initial and number(initial[sid]["initial_balance"]) != number(capital):
                    raise ValueError(f"Conflicting original balance for {sid}")
                self.baselines[sid] = symbol, started, number(capital)
                through.append(last)
                if sid in self.venues and self.venues[sid].symbol != symbol:
                    raise ValueError(f"Changed symbol for {sid}")
            for sid, pipeline in self.pipelines.items():
                if sid in previous:
                    continue
                route = db.execute(
                    "SELECT venue,account_id FROM configured_accounts WHERE strategy_id=? AND until_ms IS NULL",
                    (sid,),
                ).fetchone()
                if route and route != self.key:
                    raise ValueError(f"Run the settled account migration before changing the route for {sid}")
                record = initial.get(sid)
                if record:
                    capital = number(record["initial_balance"])
                    started = int(datetime.fromisoformat(record["start_time"]).timestamp() * 1000)
                    through.append(started)
                    self.legacy.add(sid)
                else:
                    self.new.add(sid)
                    capital = number(pipeline.spec.broker_config.initial_equity)
                    started = stamp
                if capital <= 0:
                    raise ValueError(f"Initial allocation must be positive for {sid}")
                self.baselines[sid] = pipeline.venue.symbol, started, capital
            through.extend(row[0] for row in db.execute(
                "SELECT through_ms FROM account_history_coverage WHERE venue=? AND account_id=?", self.key
            ))
            self.through = min(through)
            if db.execute(
                """SELECT 1 FROM coverage_gaps WHERE venue=? AND account_id=?
                             AND until_ms>? AND stream IN ('fills','bills')""",
                (*self.key, self.through),
            ).fetchone():
                raise ValueError(f"Missing archive coverage for {self.key}")
            if self.through < stamp - 89 * DAY_MS:
                coverage = db.execute(
                    """SELECT covered_from_ms,through_ms FROM checkpoints
                    WHERE venue=? AND account_id=? AND stream IN ('fills','bills')""",
                    self.key,
                ).fetchall()
                if len(coverage) != 2 or any(
                    left > self.through or right < stamp - 89 * DAY_MS for left, right in coverage
                ):
                    raise ValueError(f"Incomplete recovery history for {self.key}")
                self.through = min(right for _, right in coverage)
            cutovers = dict(
                db.execute(
                    """SELECT strategy_id,max(cutover_ms) FROM account_migrations
                WHERE target_venue=? AND target_account=? GROUP BY strategy_id""",
                    self.key,
                )
            )
        self.start = min(cutovers.get(sid, row[1]) for sid, row in self.baselines.items())
        self.refresh(startup=True)
        for sid, pipeline in self.pipelines.items():
            account = self.accounts[sid]
            pipeline.initial_balance = float(account.initial)
            pipeline.start_time = datetime.fromtimestamp(account.started_ms / 1000, timezone.utc).isoformat()

    def _restore_previous(self, db):
        # A daily equity observation is a cash anchor only if the strategy was flat.
        for sid in self.legacy:
            row = db.execute(
                """SELECT payload FROM utc_daily_equity WHERE strategy_id=?
                AND venue=? AND account_id=? ORDER BY day DESC LIMIT 1""",
                (sid, *self.key),
            ).fetchone()
            if not row:
                continue
            payload = json.loads(row[0])
            observed = int(datetime.fromisoformat(payload["as_of"]).timestamp() * 1000)
            if observed < self.baselines[sid][1]:
                continue
            net = ZERO
            for (raw,) in db.execute(
                """SELECT payload FROM archive WHERE venue=? AND account_id=?
                    AND strategy_id=? AND stream='fills' AND created_ms BETWEEN ? AND ?""",
                (*self.key, sid, self.baselines[sid][1], observed),
            ):
                fill = json.loads(raw)
                net += number(fill["quantity"]) * (1 if fill["effect"] == "open" else -1)
            if not net:
                db.execute(
                    "INSERT INTO opening_snapshots VALUES (?,?,?)", (sid, observed, str(number(payload["equity"])))
                )

    def _collect(self, end, startup, active):
        records = []
        left = max(self.start, self.through - 120_000)
        with closing(connect(self.path)) as db:
            missing = [
                stamp
                for symbol, cid, stamp in db.execute(
                    """SELECT symbol,client_id,created_ms FROM order_ownership
                   WHERE venue=? AND account_id=? AND status!='done'""",
                    self.key,
                )
                if (symbol, cid) not in active
            ]
        for stream in STREAMS:
            begin = left
            if stream in ("orders", "conditional_orders"):
                if not self.events and not startup and not missing:
                    continue
                if missing:
                    begin = max(self.start, min(begin, min(missing) - 60_000))
            while begin <= end:
                right = min(end, begin + 6 * DAY_MS - 1)
                records.extend(self.client.records(stream, begin, right))
                begin = right + 1
        return records

    def refresh(self, *, startup=False):
        with self.lock:
            try:
                for delay in (0, 0.3, 0.5):
                    if delay:
                        time.sleep(delay)
                    try:
                        self._refresh(startup)
                        break
                    except PositionMismatch:
                        if not self.events or delay == 0.5:
                            raise
            except Exception:
                self.reconciled = False
                raise
            self.reconciled = True

    def _refresh(self, startup):
        active = {
            (symbol, cid): oid
            for symbol, venue in self.adapters.items()
            for cid, oid in venue.managed_orders().items()
        }
        end = now_ms()
        records = self._collect(end, startup, active)
        positions = self.client.snapshot("positions").payload["records"]
        wallet = self.client.snapshot("equity").payload["records"][0]["balance"]
        accounts = {
            sid: LogicalAccount(sid, symbol, started, initial, initial, initial)
            for sid, (symbol, started, initial) in self.baselines.items()
        }
        with closing(connect(self.path)) as db, db:
            save_rows(db, self.source, records)
            if startup:
                db.commit()
                assign_records(db)
                db.commit()
                if self.bnb:
                    # Value missed trades before applying startup capital transfers at NAV.
                    missing = db.execute(
                        """SELECT DISTINCT a.created_ms/60000*60000-60000
                           FROM archive a, json_each(a.payload,'$.fees') f
                           WHERE a.venue=? AND a.account_id=? AND a.stream='fills'
                             AND a.created_ms BETWEEN ? AND ? AND json_extract(f.value,'$.asset')='BNB'
                             AND a.created_ms/60000*60000-60000 NOT IN (SELECT open_ms FROM bnb_spot_closes)""",
                        (*self.key, self.start, end),
                    ).fetchall()
                    for minute, in missing:
                        spot_close(self.path, minute)
            if not db.in_transaction:
                db.execute("BEGIN IMMEDIATE")
            if startup:
                self._restore_previous(db)
            revision = self._revision(db)
            rebuild = startup or self.events is not None or revision != self.revision or bool(self.pending)
            owners, pending = reconcile_orders(db, self.key, active, rebuild)
            if rebuild:
                replay(db, self.key, accounts, self.start, end, owners)
            else:
                accounts = {sid: replace(a) for sid, a in self.accounts.items()}
            real = value_accounts(accounts, positions, wallet)
            if startup:
                for sid, pipeline in self.pipelines.items():
                    if sid in self.new and pipeline.spec.capital_transfers:
                        raise ValueError("Set initial_equity for new strategies before applying transfers")
                    for item in pipeline.spec.capital_transfers:
                        transfer(db, accounts[sid], item["reference"], number(item["amount"]), end)
                if pending:
                    raise ValueError(f"Unresolved orders for {sorted(pending)}")
            available = real - sum((a.equity for a in accounts.values()), ZERO)
            if startup and available < (-TOLERANCE if any(a.quantity for a in accounts.values()) else ZERO):
                raise ValueError(f"Insufficient unallocated equity on {self.key}, shortfall {-available} USDT")
            self._persist(db, accounts, real, available, end)
            db.execute("INSERT OR REPLACE INTO account_history_coverage VALUES (?,?,?)", (*self.key, end))
        if self.events:
            self.events.reset(wallet, end)
        self.revision = revision
        self.accounts = accounts
        self.real_equity = real
        self.unallocated = available
        self.through = end
        self.updated = datetime.now(timezone.utc)
        self.pending = pending
        if self.bnb and any(a.pending_fees for a in accounts.values()):
            self.bnb.wake.set()
        self._protect()

    def _revision(self, db):
        return db.execute(
            "SELECT revision FROM ledger_versions WHERE venue=? AND account_id=?", self.key
        ).fetchone()

    def _persist(self, db, accounts, real, available, stamp, *, checked=True):
        for sid, account in accounts.items():
            if account.quantity and sid not in self.venues:
                raise ValueError(f"Missing strategy configuration for open position {sid}")
            db.execute(
                """INSERT OR REPLACE INTO logical_accounts VALUES
                (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    sid,
                    *self.key,
                    account.symbol,
                    account.started_ms,
                    str(account.initial),
                    str(account.balance),
                    str(account.equity),
                    str(account.units),
                    str(account.quantity),
                    str(account.cost),
                    account.opened_ms,
                    stamp,
                ),
            )
        if not checked:
            return
        db.execute(
            "INSERT OR REPLACE INTO account_reconciliation VALUES (?,?,?,?,?)",
            (*self.key, stamp, str(real), str(available)),
        )
        self._daily(db, accounts, stamp)

    def _daily(self, db, accounts, stamp):
        observed = datetime.fromtimestamp(stamp / 1000, timezone.utc)
        if observed.hour or observed.minute:
            return
        day = str(observed.date() - timedelta(days=1))
        for sid, a in accounts.items():
            if a.pending_fees or a.units <= 0 or a.started_ms >= stamp - stamp % DAY_MS:
                continue
            payload = json.dumps(
                dict(
                    equity=float(a.equity),
                    balance=float(a.balance),
                    nav=float(a.equity / a.units),
                    as_of=observed.isoformat(),
                )
            )
            db.execute("INSERT OR IGNORE INTO utc_daily_equity VALUES (?,?,?,?,?)", (sid, day, *self.key, payload))

    def submit(self, sid, role, side, quantity, execution_id, trigger=None, stop=None, target=None):
        venue = self.venues[sid]
        cid = venue.managed_client_id(role, execution_id)
        with closing(connect(self.path)) as db, db:
            db.execute(
                """INSERT INTO order_ownership VALUES
                (?,?,?,?,?,?,?,?,?,NULL,'pending',?,?,?)""",
                (
                    *self.key,
                    venue.symbol,
                    cid,
                    sid,
                    role,
                    side,
                    str(quantity),
                    now_ms(),
                    str(trigger) if trigger else None,
                    str(stop or 0),
                    str(target or 0),
                ),
            )
        was_pending = sid in self.pending
        self.pending.add(sid)
        try:
            oid, result = venue.managed_submit(role, side, quantity, cid, trigger)
        except SubmissionRejected, ValueError:
            with closing(connect(self.path)) as db, db:
                db.execute(
                    """UPDATE order_ownership SET status='done' WHERE venue=? AND
                           account_id=? AND client_id=?""",
                    (*self.key, cid),
                )
            if not was_pending:
                self.pending.discard(sid)
            raise
        except Exception:
            self.changed.set()
            raise
        with closing(connect(self.path)) as db, db:
            db.execute(
                """UPDATE order_ownership SET order_id=?,status=? WHERE venue=? AND
                       account_id=? AND client_id=?""",
                (oid, "active" if trigger else "pending", *self.key, cid),
            )
        if trigger and not was_pending:
            self.pending.discard(sid)
        if self.events:
            self.logger.info(
                "Binance order acknowledged | strategy_id=%s symbol=%s role=%s client_id=%s "
                "order_id=%s quantity=%s executed_quantity=%s",
                sid, venue.symbol, role, cid, oid, quantity, result.get("executedQty"),
            )
        return result

    def _active(self, sid):
        with closing(connect(self.path)) as db:
            return db.execute(
                """SELECT client_id,order_id,role,quantity,trigger_price
                FROM order_ownership WHERE strategy_id=? AND status='active'""",
                (sid,),
            ).fetchall()

    def cancel(self, sid, cid, oid):
        venue = self.venues[sid]
        started = time.monotonic()
        if self.events:
            self.logger.info(
                "Binance protective cancel started | strategy_id=%s symbol=%s client_id=%s algo_id=%s start_ms=%d",
                sid, venue.symbol, cid, oid, now_ms(),
            )
        acknowledged = None
        confirmed = False
        try:
            venue.managed_cancel(cid, oid)
            acknowledged = time.monotonic()
            if cid in venue.managed_orders():
                raise RuntimeError(f"Cancellation not confirmed for {cid}")
            confirmed = True
        finally:
            if self.events:
                log = self.logger.info if confirmed else self.logger.warning
                log(
                    "Binance protective cancel finished | strategy_id=%s symbol=%s client_id=%s algo_id=%s "
                    "confirmed=%s ack_ms=%s total_ms=%.1f",
                    sid, venue.symbol, cid, oid, confirmed,
                    round((acknowledged - started) * 1000, 1) if acknowledged is not None else None,
                    (time.monotonic() - started) * 1000,
                )
        with closing(connect(self.path)) as db, db:
            db.execute(
                """UPDATE order_ownership SET status='done' WHERE venue=? AND
                        account_id=? AND client_id=?""",
                (*self.key, cid),
            )

    def _protect(self, owner=None):
        """Resize only the remaining logical quantity, including after partial exits."""
        for sid, account in self.accounts.items():
            if sid not in self.venues or (owner and sid != owner):
                continue
            if sid in self.pending:
                with closing(connect(self.path)) as db:
                    unresolved = db.execute(
                        """SELECT role FROM order_ownership
                        WHERE strategy_id=? AND status='pending'""",
                        (sid,),
                    ).fetchall()
                if unresolved != [("open",)]:
                    continue
            prices = {}
            self.prices[sid] = prices
            for cid, oid, role, quantity, trigger in self._active(sid):
                if number(quantity) != abs(account.quantity):
                    self.cancel(sid, cid, oid)
                else:
                    prices[role] = number(trigger)
            if not account.quantity:
                continue
            with closing(connect(self.path)) as db:
                entry = db.execute(
                    """SELECT stop_pct,target_pct FROM order_ownership
                    WHERE strategy_id=? AND role='open' ORDER BY created_ms DESC LIMIT 1""",
                    (sid,),
                ).fetchone()
            if entry:
                self._bracket(sid, account.direction, abs(account.quantity), account.cost, *entry, prices)

    def _bracket(self, sid, side, quantity, cost, stop, target, prices):
        for role, pct, sign in (("sl", stop, -1), ("tp", target, 1)):
            if not number(pct or 0) or role in prices:
                continue
            price = cost * (1 + sign * (1 if side == "long" else -1) * number(pct))
            try:
                self.submit(sid, role, side, quantity, uuid.uuid4().hex, trigger=price)
            except SubmissionRejected, ValueError:
                for cid, oid, *_ in self._active(sid):
                    self.cancel(sid, cid, oid)
                self.submit(sid, "close", side, quantity, uuid.uuid4().hex)
                self.changed.set()
                raise
            prices[role] = price

    def execute(self, sid, role, quantity, execution_id, side=None, stop=None, target=None):
        with self.lock:
            if self.events:
                self.sync_events()
            if self.events and not self.events.connected and role == "open":
                raise RuntimeError("Binance account stream disconnected")
            if not self.reconciled or sid in self.pending:
                raise RuntimeError(f"Reconcile the account before submitting for {sid}")
            account = self.accounts[sid]
            if quantity <= 0:
                raise ValueError("Order size must be positive")
            if role == "open":
                if account.pending_fees:
                    raise RuntimeError(f"Awaiting BNB commission valuation for {sid}")
                if self.unallocated < -TOLERANCE or account.equity <= 0:
                    raise ValueError("Resolve the capital deficit before opening a position")
                if account.quantity:
                    raise ValueError(f"Logical account {sid} already holds a position")
                if any(not ZERO <= number(pct or 0) < 1 for pct in (stop, target)):
                    raise ValueError("Invalid protective distance")
            else:
                if not account.quantity:
                    return None
                side = account.direction
                quantity = min(quantity, abs(account.quantity))
                for cid, oid, *_ in self._active(sid):
                    self.cancel(sid, cid, oid)
            try:
                result = self.submit(sid, role, side, quantity, execution_id, stop=stop, target=target)
            except SubmissionRejected, ValueError:
                if role == "close":
                    self._protect()
                raise
            if role == "open" and (stop or target):
                # Binance RESULT and Bitget detail already include confirmed execution.
                # Bybit acknowledges asynchronously and is protected on reconciliation.
                filled = number(result.get("executedQty") or result.get("baseVolume") or 0)
                cost = number(result.get("avgPrice") or result.get("priceAvg") or 0)
                if filled and cost:
                    self._bracket(sid, side, filled, cost, stop, target, {})
            if self.events:
                self.sync_events(awaiting=sid)
                if sid not in self.pending:
                    return result
            for attempt in range(3):
                try:
                    self.refresh()
                except ValueError:
                    if attempt == 2 or sid not in self.pending:
                        raise
                else:
                    if sid not in self.pending:
                        break
                time.sleep(0.25)
            if sid in self.pending:
                self.changed.set()
                self.logger.warning("Submission awaiting exchange reconciliation for %s", sid)
            return result

    def sync_events(self, awaiting=None):
        """Consume queued events under the account lock, including during submission."""
        if not self.reconciled:
            self.refresh()
        try:
            self.events.drain()
            if awaiting and awaiting in self.pending:
                deadline = time.monotonic() + 1
                while awaiting in self.pending and (remaining := deadline - time.monotonic()) > 0:
                    self.events.drain(remaining)
            if self.pending:
                if not awaiting and self.events.partial_deadline and time.monotonic() < self.events.partial_deadline:
                    self.events.next_check = self.events.partial_deadline
                    return
                raise RecoveryRequired("Incomplete submission or partial fill")
            if time.monotonic() >= self.events.next_check:
                self.events.check()
            return
        except (RecoveryRequired, ValueError, KeyError) as error:
            self.logger.info("Recovering shared account %s: %s | awaiting=%s", self.key, error, awaiting)
            self.events.log_health(force=True)
            self.events.log_pending()
        except Exception:
            self.reconciled = False
            raise
        self.reconciled = False
        started = time.monotonic()
        try:
            self.refresh()
        finally:
            self.logger.info(
                "Binance recovery finished | account=%s reconciled=%s pending=%s elapsed_ms=%.1f",
                self.key[1], self.reconciled, sorted(self.pending), (time.monotonic() - started) * 1000,
            )

    def _monitor(self):
        while True:
            timeout = 10
            if self.events and self.reconciled:
                timeout = max(0, self.events.next_check - time.monotonic())
            self.changed.wait(timeout)
            self.changed.clear()
            if self.stop.is_set():
                break
            try:
                with self.lock:
                    if self.stop.is_set():
                        break
                    if self.events:
                        self.events.log_health()
                        self.sync_events()
                    else:
                        self.refresh()
            except Exception:
                self.logger.exception("Logical account reconciliation failed for %s", self.key)

    def close(self):
        if self.events:
            next(iter(self.venues.values())).account_event = None
        self.stop.set()
        self.changed.set()
        if self.bnb and self.bnb.ident is not None:
            self.bnb.wake.set()
            self.bnb.join()
        if self.worker.ident is not None:
            self.worker.join()
        self.session.close()
