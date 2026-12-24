"""Value Binance commissions and maintain an opt-in USD-M fee reserve."""

import threading
import time
from contextlib import closing
from dataclasses import replace
from decimal import ROUND_DOWN, Decimal

import requests

from trade.account.ledger import number
from trade.recording.history import connect
from trade.recording.history_records import DAY_MS


def now_ms():
    return time.time_ns() // 1_000_000


def spot_close(path, minute):
    """Cache the exact closed spot candle for both event processing and replay."""
    if minute % 60_000 or minute + 60_000 > now_ms():
        raise ValueError("Expected a closed UTC minute")
    with closing(connect(path)) as db:
        row = db.execute("SELECT close_usdt FROM bnb_spot_closes WHERE open_ms=?", (minute,)).fetchone()
        if row:
            return number(row[0])
        response = requests.get(
            "https://api.binance.com/api/v3/klines",
            params={
                "symbol": "BNBUSDT",
                "interval": "1m",
                "startTime": minute,
                "endTime": minute + 59_999,
                "limit": 1,
            },
            timeout=4,
        )
        response.raise_for_status()
        (candle,) = response.json()
        price = number(candle[4])
        if candle[0] != minute or candle[6] != minute + 59_999 or price <= 0:
            raise ValueError("Invalid BNBUSDT spot candle")
        with db:
            db.execute("INSERT OR IGNORE INTO bnb_spot_closes VALUES (?,?)", (minute, str(price)))
        return number(
            db.execute("SELECT close_usdt FROM bnb_spot_closes WHERE open_ms=?", (minute,)).fetchone()[0]
        )


class BnbService(threading.Thread):
    MINIMUM = Decimal(20)
    TARGET = Decimal(50)

    def __init__(self, manager, pipeline):
        super().__init__(daemon=True, name=f"bnb-{manager.key[1]}")
        self.manager = manager
        self.account = manager.key[1]
        self.venue = pipeline.venue
        self.enabled = getattr(pipeline.spec, "bnb_reserve", False)
        self.notifier = pipeline.notifier if self.enabled else None
        self.wake = threading.Event()

    def settle(self):
        m = self.manager
        with m.lock:
            minutes = {minute for a in m.accounts.values() for _, minute, _ in a.pending_fees}
        for minute in sorted(minutes):
            price = spot_close(m.path, minute)
            with m.lock:
                accounts = m.accounts.copy()
                available = m.unallocated
                with closing(connect(m.path)) as db, db:
                    db.execute("BEGIN IMMEDIATE")
                    for sid, a in m.accounts.items():
                        for rid, stamp, amount in a.pending_fees:
                            if stamp != minute:
                                continue
                            args = sid, rid
                            (fee,) = db.execute(
                                "SELECT fee FROM strategy_ledger WHERE strategy_id=? AND stream='fills' AND record_id=?",
                                args,
                            ).fetchone()
                            delta = amount * price
                            db.execute(
                                "UPDATE strategy_ledger SET fee=? WHERE strategy_id=? AND stream='fills' AND record_id=?",
                                (str(number(fee) + delta), *args),
                            )
                            current = accounts[sid]
                            accounts[sid] = replace(
                                current,
                                balance=current.balance + delta,
                                pending_fees=tuple(f for f in current.pending_fees if f[0] != rid),
                            )
                            available -= delta
                    m._persist(db, accounts, m.real_equity, available, now_ms(), checked=False)
                m.accounts, m.unallocated = accounts, available

    def request(self, method, endpoint, **params):
        return self.venue._request(method, "/fapi/" + endpoint, params, signed=True)

    def alert(self, message):
        m = self.manager
        with closing(connect(m.path)) as db, db:
            row = db.execute(
                "SELECT last_alert_ms FROM bnb_reserve WHERE account_id=?", (self.account,)
            ).fetchone()
            if row and now_ms() - row[0] < DAY_MS:
                return
            if self.notifier.send(f"Binance BNB reserve | {self.account}\n{message}"):
                db.execute("UPDATE bnb_reserve SET last_alert_ms=? WHERE account_id=?", (now_ms(), self.account))

    def confirm(self, quote):
        result = self.request("GET", "v1/convert/orderStatus", quoteId=quote)
        status = result["orderStatus"]
        if status not in ("SUCCESS", "FAIL"):
            return False
        with closing(connect(self.manager.path)) as db, db:
            db.execute(
                "UPDATE bnb_conversions SET status=? WHERE account_id=? AND quote_id=?",
                (status, self.account, quote),
            )
            db.execute(
                "UPDATE bnb_reserve SET pending_quote=NULL WHERE account_id=? AND pending_quote=?",
                (self.account, quote),
            )
            if status == "SUCCESS":
                db.execute(
                    "UPDATE bnb_reserve SET last_success_ms=?,last_alert_ms=0 WHERE account_id=?",
                    (now_ms(), self.account),
                )
        self.manager.logger.info("BNB reserve conversion | status=%s", status)
        if status == "FAIL":
            raise RuntimeError("BNB reserve conversion failed")
        return True

    def maintain(self):
        m = self.manager
        with closing(connect(m.path)) as db, db:
            db.execute("INSERT OR IGNORE INTO bnb_reserve(account_id) VALUES (?)", (self.account,))
            pending, last = db.execute(
                "SELECT pending_quote,last_success_ms FROM bnb_reserve WHERE account_id=?", (self.account,)
            ).fetchone()
        if pending:
            if not self.confirm(pending):
                raise RuntimeError("Unconfirmed BNB reserve conversion")
            return
        if now_ms() - last < 600_000:
            return
        with m.lock:
            if not m.reconciled or m.pending or any(a.pending_fees for a in m.accounts.values()):
                return
        stamp = now_ms()
        price = spot_close(m.path, stamp - stamp % 60_000 - 60_000)
        balances = {row["asset"]: row for row in self.request("GET", "v3/balance")}
        held = number(balances["BNB"]["availableBalance"])
        if held < 0:
            raise ValueError("Negative BNB balance")
        value = held * price
        if value >= self.MINIMUM:
            with closing(connect(m.path)) as db, db:
                db.execute("UPDATE bnb_reserve SET last_alert_ms=0 WHERE account_id=?", (self.account,))
            return
        needed = self.TARGET - value
        spendable = number(balances["USDT"]["maxWithdrawAmount"])
        quantity = (needed / price).quantize(Decimal("0.00000001"), rounding=ROUND_DOWN)
        cost = needed
        if min(m.unallocated, spendable) >= needed:
            quote = self.request(
                "POST", "v1/convert/getQuote", fromAsset="USDT", toAsset="BNB", toAmount=format(quantity, "f")
            )
            cost = number(quote["fromAmount"])
            if number(quote["toAmount"]) != quantity or cost <= 0 or abs(cost / needed - 1) > Decimal("0.01"):
                raise ValueError("BNB quote outside the 1% price guard")
            with m.lock:
                if (
                    m.stop.is_set()
                    or not self.enabled
                    or not m.reconciled
                    or m.pending
                    or m.changed.is_set()
                    or not m.events.connected
                    or now_ms() >= int(quote["validTimestamp"]) - 500
                    or abs(m.events.wallet - number(balances["USDT"]["balance"])) > Decimal("0.00001")
                ):
                    return
                if min(m.unallocated, spendable) >= max(needed, cost):
                    qid = str(quote["quoteId"])
                    # Commit intent before the only money-moving request. An uncertain
                    # response is resolved by quote ID, never by submitting again.
                    with closing(connect(m.path)) as db, db:
                        changed = db.execute(
                            "UPDATE bnb_reserve SET pending_quote=? WHERE account_id=? AND pending_quote IS NULL",
                            (qid, self.account),
                        )
                        if changed.rowcount != 1:
                            return
                        db.execute(
                            "INSERT INTO bnb_conversions VALUES (?,?,?,?,?,?)",
                            (self.account, qid, now_ms(), str(cost), str(quantity), "PENDING"),
                        )
                    try:
                        self.request("POST", "v1/convert/acceptQuote", quoteId=qid)
                    finally:
                        m.events.next_check = 0
                        m.changed.set()
                    for delay in (0.2, 1, 2):
                        if m.stop.wait(delay) or self.confirm(qid):
                            return
                    raise RuntimeError("BNB conversion awaiting confirmation")
        self.alert(
            f"Insufficient funds. No BNB purchased.\nBNB value {value:.4f} USDT, target 50 USDT.\n"
            f"Required {cost:.4f}, unallocated {m.unallocated:.4f}, withdrawable {spendable:.4f} USDT.\n"
            f"Shortfall {max(cost, needed) - min(m.unallocated, spendable):.4f} USDT."
        )

    def run(self):
        m = self.manager
        next_check = 0
        while not m.stop.is_set():
            self.wake.clear()
            if m.stop.is_set():
                return
            try:
                self.settle()
            except Exception:
                m.logger.exception("BNB commission valuation pending")
                self.wake.wait(5)
                continue
            if self.enabled and time.monotonic() >= next_check:
                next_check = time.monotonic() + 600
                try:
                    self.maintain()
                except Exception as exc:  # noqa: BLE001 - avoid logging signed URLs
                    m.logger.error("BNB reserve check failed | error=%s", type(exc).__name__)
                    next_check = time.monotonic() + 60
            self.wake.wait(max(0, next_check - time.monotonic()) if self.enabled else None)
