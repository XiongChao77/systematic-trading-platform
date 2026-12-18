"""Apply Binance user data to one shared ledger under the account manager lock."""

import time
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from queue import Empty, SimpleQueue

from trade.account.ledger import (
    TOLERANCE,
    ZERO,
    PositionMismatch,
    allocate_funding,
    number,
    value_accounts,
)
from trade.recording.archive import save_rows
from trade.recording.history import connect
from trade.venue.live.binance.history import normalize


class RecoveryRequired(Exception):
    """The stream cannot safely determine the next account state."""


class WalletMismatch(RecoveryRequired):
    """A wallet snapshot differs from the expected cash balance."""


def trade_record(order):
    return normalize(
        "fills",
        {
            "id": order["t"],
            "time": order["T"],
            "symbol": order["s"],
            "orderId": order["i"],
            "side": order["S"],
            "positionSide": order["ps"],
            "price": order["L"],
            "qty": order["l"],
            "quoteQty": number(order["L"]) * number(order["l"]),
            "realizedPnl": order["rp"],
            "commissionAsset": order.get("N") or "USDT",
            "commission": order.get("n") or "0",
            "maker": order["m"],
        },
    )


class BinanceEvents:
    def __init__(self, manager):
        self.manager = manager
        self.queue = SimpleQueue()
        self.next_check = 0
        self.wallet = ZERO
        self.latest = 0
        self.partial_deadline = None
        self.connected = True

    def receive(self, payload):
        # Never wait for REST or the manager lock on the socket thread.
        if payload["e"] in ("disconnect", "reconnect"):
            self.connected = payload["e"] == "reconnect"
        self.queue.put(payload)
        self.manager.changed.set()

    def reset(self, wallet, stamp):
        self.wallet = number(wallet)
        self.latest = stamp
        self.partial_deadline = None
        self.next_check = time.monotonic() + 10

    def _order(self, db, accounts, pending, order):
        m = self.manager
        row = db.execute(
            """SELECT strategy_id,side,role,quantity,order_id,status FROM order_ownership
               WHERE venue=? AND account_id=? AND symbol=? AND client_id=?""",
            (*m.key, order["s"], order["c"]),
        ).fetchone()
        if not row:
            raise RecoveryRequired("Unknown order")
        sid, side, role, requested, oid, status = row
        if order["x"] != "TRADE":
            if status != "done" and order["X"] in ("CANCELED", "EXPIRED", "REJECTED", "EXPIRED_IN_MATCH"):
                raise RecoveryRequired("Unexpected terminal order state")
            return
        record = trade_record(order)
        if db.execute(
            "SELECT 1 FROM archive WHERE venue=? AND account_id=? AND stream='fills' AND record_id=?",
            (*m.key, record.record_id),
        ).fetchone():
            return
        data = record.payload
        if (
            status == "done"
            or side != order["ps"].lower()
            or (role == "open") != (data["effect"] == "open")
            or (oid and oid != record.order_id and (role in ("open", "close") or status == "pending"))
        ):
            raise RecoveryRequired("Order identity or direction mismatch")
        # A triggered conditional order has a different exchange ID from its parent.
        previous = sum(
            (
                number(q)
                for (q,) in db.execute(
                    """SELECT json_extract(payload,'$.quantity') FROM archive
               WHERE venue=? AND account_id=? AND symbol=? AND order_id=? AND stream='fills'""",
                    (*m.key, record.symbol, record.order_id),
                )
            ),
            ZERO,
        )
        total = previous + number(data["quantity"])
        complete = total == number(requested)
        if total != number(order["z"]) or total > number(requested) or complete != (order["X"] == "FILLED"):
            raise RecoveryRequired("Missing or inconsistent partial fills")
        account = accounts[sid]
        profit, wallet_fee, converted = account.fill(
            record.created_ms, data, side, db=db, record_id=record.record_id, venue=m.key[0]
        )
        fee = wallet_fee + converted
        if not account.mark or (not previous and role == "open"):
            account.mark = number(data["price"])
        # Wallet PnL uses Binance's aggregate entry cost. The logical
        # strategy ledger uses the owner's own cost for the same trade.
        self.wallet += number(data["realized_pnl"]) + wallet_fee
        self.latest = max(self.latest, record.created_ms)
        save_rows(db, m.source, [record])
        db.execute(
            "UPDATE archive SET strategy_id=? WHERE venue=? AND account_id=? AND stream='fills' AND record_id=?",
            (sid, *m.key, record.record_id),
        )
        db.execute(
            "INSERT INTO strategy_ledger VALUES (?,?,?,?,?,?,?,?)",
            (sid, "fills", record.record_id, record.created_ms, str(profit), str(fee), "0", "0"),
        )
        db.execute(
            "UPDATE order_ownership SET order_id=?,status=? WHERE venue=? AND account_id=? AND client_id=?",
            (record.order_id, "done" if complete else "pending", *m.key, order["c"]),
        )
        if db.execute("SELECT 1 FROM order_ownership WHERE strategy_id=? AND status='pending'", (sid,)).fetchone():
            pending.add(sid)
        else:
            pending.discard(sid)
        return sid, converted

    def _funding(self, db, accounts, stamp, bills, delta):
        m = self.manager
        # Cross-margin events may contain only a wallet total. Use canonical
        # income IDs so later history recovery cannot book the same fee twice.
        matched = [r for r in bills if r.payload["kind"] == "funding" and r.payload["asset"] == "USDT"]
        if not matched or abs(sum((number(r.payload["amount"]) for r in matched), ZERO) - delta) > TOLERANCE:
            raise RecoveryRequired("Funding details not available")
        for r in matched:
            if db.execute(
                "SELECT 1 FROM archive WHERE venue=? AND account_id=? AND stream='bills' AND record_id=?",
                (*m.key, r.record_id),
            ).fetchone():
                continue
            if r.created_ms < self.latest:
                raise RecoveryRequired("Late funding settlement")
            amount = number(r.payload["amount"])
            save_rows(db, m.source, [r])
            for sid, share in allocate_funding(accounts.values(), r.symbol, amount):
                db.execute(
                    "INSERT INTO strategy_ledger VALUES (?,?,?,?,?,?,?,?)",
                    (sid, "bills", r.record_id, r.created_ms, "0", "0", str(share), "0"),
                )
            self.wallet += amount
        self.latest = max(stamp, self.latest)

    def apply(self, payload):
        m = self.manager
        kind = payload["e"]
        if kind == "disconnect":
            self.next_check = 0
            return
        if kind == "reconnect":
            raise RecoveryRequired("User stream reconnected")
        if kind == "CONDITIONAL_ORDER_TRIGGER_REJECT":
            raise RecoveryRequired("Conditional trigger rejected")
        if kind == "ALGO_UPDATE":
            order = payload["o"]
            with closing(connect(m.path)) as db:
                row = db.execute(
                    "SELECT status FROM order_ownership WHERE venue=? AND account_id=? AND client_id=?",
                    (*m.key, order["caid"]),
                ).fetchone()
            if not row or (row[0] != "done" and order["X"] in ("CANCELED", "EXPIRED", "REJECTED")):
                raise RecoveryRequired("Unexpected conditional order change")
            return
        bills = None
        delta = ZERO
        if kind == "ACCOUNT_UPDATE":
            update = payload["a"]
            cash = next((b for b in update["B"] if b["a"] == "USDT"), None)
            if update["m"] == "ORDER":
                # The balance and trade notifications can arrive in either order.
                # Only a trade carries enough information to assign a position.
                mismatch = cash and abs(number(cash["wb"]) - self.wallet) > TOLERANCE
                for position in update.get("P", []):
                    size = sum(
                        (
                            a.quantity
                            for a in m.accounts.values()
                            if a.quantity and a.symbol == position["s"] and a.direction == position["ps"].lower()
                        ),
                        ZERO,
                    )
                    mismatch = mismatch or size != number(position["pa"])
                if mismatch:
                    self.next_check = min(self.next_check, time.monotonic() + 0.5)
                return
            if not cash:
                return
            stamp = int(payload["T"])
            delta = number(cash["bc"])
            if update["m"] == "FUNDING_FEE":
                bills = list(m.client.records("bills", stamp - 2000, stamp + 2000))
            elif update["m"] in ("DEPOSIT", "WITHDRAW", "ASSET_TRANSFER", "MARGIN_TRANSFER", "COIN_SWAP_WITHDRAW", "COIN_SWAP_DEPOSIT"):
                if number(cash["wb"]) == self.wallet:
                    return
                if abs(self.wallet + delta - number(cash["wb"])) > TOLERANCE:
                    raise RecoveryRequired("Unexpected transfer balance")
                self.wallet += delta
            else:
                raise RecoveryRequired("Unclassified balance change")
        accounts = {sid: replace(a) for sid, a in m.accounts.items()}
        pending = m.pending.copy()
        owner = None
        converted = ZERO
        with closing(connect(m.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if m._revision(db) != m.revision:
                raise RecoveryRequired("Archive changed outside the event worker")
            if kind == "ORDER_TRADE_UPDATE":
                booked = self._order(db, accounts, pending, payload["o"])
                if not booked:
                    return
                owner, converted = booked
            elif bills is not None:
                self._funding(db, accounts, stamp, bills, delta)
            revision = m._revision(db)
            available = m.unallocated - converted + (delta if kind == "ACCOUNT_UPDATE" and bills is None else ZERO)
            real = available + sum((a.equity for a in accounts.values()), ZERO)
            m._persist(db, accounts, real, available, time.time_ns() // 1_000_000, checked=False)
        m.accounts, m.pending, m.revision = accounts, pending, revision
        m.real_equity, m.unallocated = real, available
        m.updated = datetime.now(UTC)
        if owner and accounts[owner].pending_fees:
            m.bnb.wake.set()
        if owner and owner in pending:
            # A market RESULT may already have protected the entire order.
            # Do not shrink that bracket while its partial trades are arriving.
            if self.partial_deadline is None:
                self.partial_deadline = time.monotonic() + 0.5
                self.next_check = min(self.next_check, self.partial_deadline)
        elif owner:
            if not pending:
                self.partial_deadline = None
            m._protect(owner)

    def drain(self, timeout=0):
        while True:
            try:
                payload = self.queue.get(timeout=timeout)
            except Empty:
                return
            try:
                self.apply(payload)
            except Exception:
                self.manager.reconciled = False
                raise
            timeout = 0

    def check(self):
        try:
            self._check_snapshot()
        except (PositionMismatch, WalletMismatch):
            # Let a concurrent trade notification catch up before reading history.
            self.drain(0.3)
            self._check_snapshot()

    def _check_snapshot(self):
        m = self.manager
        positions = m.client.snapshot("positions").payload["records"]
        wallet = number(m.client.snapshot("equity").payload["records"][0]["balance"])
        if not self.queue.empty():
            self.drain()
            self.next_check = time.monotonic() + 0.5
            return
        accounts = {sid: replace(a) for sid, a in m.accounts.items()}
        real = value_accounts(accounts, positions, wallet)
        if abs(self.wallet - wallet) > TOLERANCE:
            raise WalletMismatch("Wallet balance mismatch")
        available = real - sum((a.equity for a in accounts.values()), ZERO)
        stamp = time.time_ns() // 1_000_000
        with closing(connect(m.path)) as db, db:
            m._persist(db, accounts, real, available, stamp)
        m.accounts, m.real_equity, m.unallocated = accounts, real, available
        m.updated = datetime.now(UTC)
        self.next_check = time.monotonic() + 10
