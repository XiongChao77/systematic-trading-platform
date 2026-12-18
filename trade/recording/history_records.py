"""Exchange-independent records for linear USDT futures history."""

from dataclasses import dataclass
from decimal import Decimal

DAY_MS = 86_400_000
STREAMS = ("bills", "orders", "fills", "conditional_orders")


@dataclass(frozen=True)
class Record:
    stream: str
    record_id: str
    created_ms: int
    payload: dict
    symbol: str = ""
    order_id: str = ""
    client_order_id: str = ""
    updated_ms: int | None = None

    def __post_init__(self):
        if not self.record_id or self.record_id == "None" or self.created_ms <= 0:
            raise ValueError(f"Invalid {self.stream} identifier or time")


def amount(value):
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError("Invalid history amount")
    return str(number)


def bill(key, stamp, kind, value, fee, balance, asset, symbol="", order="", trade=""):
    # All signed amounts represent the change to wallet cash, including fees.
    return Record("bills", str(key), int(stamp), {
        "asset": asset, "kind": kind, "amount": amount(value), "fee": amount(fee),
        "balance": amount(balance) if balance not in (None, "") else None,
        "trade_id": str(trade or ""),
    }, symbol or "", str(order or ""))


def trade_key(symbol, key):
    return f"{symbol}:{key}"


def fill(key, stamp, symbol, order, side, effect, price, quantity, quote, pnl, fees, liquidity):
    side = side.lower()
    if not key or not order or not symbol or side not in ("buy", "sell"):
        raise ValueError("Invalid fill identity")
    return Record("fills", trade_key(symbol, key), int(stamp), {
        "trade_id": str(key), "side": side, "effect": effect,
        "price": amount(price), "quantity": amount(quantity), "quote_volume": amount(quote),
        "realized_pnl": None if pnl in ("", None) else amount(pnl),
        "fees": fees, "liquidity": liquidity.lower(),
    }, symbol, str(order))


def order(key, created, updated, symbol, client, side, position_side, kind, status,
          quantity, price, filled, average, *, trigger=None, conditional=False, executed=None):
    if not key or not symbol:
        raise ValueError("Invalid order identity")
    stream = "conditional_orders" if conditional else "orders"
    return Record(stream, f"{symbol}:{key}", int(created), {
        "side": side.lower(), "position_side": position_side.lower(),
        "type": kind.lower(), "status": status.lower(),
        "quantity": amount(quantity or 0), "price": amount(price or 0),
        "filled_quantity": amount(filled or 0), "average_price": amount(average or 0),
        "trigger_price": amount(trigger or 0), "source_order_id": str(key),
    }, symbol, str(executed or key), str(client or ""), int(updated or created))


def equity(stamp, total, unrealized, available, balance=None):
    wallet = Decimal(str(total)) - Decimal(str(unrealized)) if balance is None else balance
    return Record("equity", str(stamp), int(stamp), {"records": [{
        "asset": "USDT", "equity": amount(total), "balance": amount(wallet),
        "unrealized_pnl": amount(unrealized), "available": amount(available) if available else None,
    }]})


def position(symbol, side, size, entry, mark, unrealized, leverage, liquidation):
    return {"symbol": symbol, "side": side.lower(), "quantity": amount(abs(Decimal(str(size)))),
            "entry_price": amount(entry or 0), "mark_price": amount(mark or 0),
            "unrealized_pnl": amount(unrealized or 0), "leverage": amount(leverage) if leverage else None,
            "liquidation_price": amount(liquidation) if liquidation else None}


def positions(stamp, rows):
    return Record("positions", str(stamp), int(stamp), {"records": list(rows)})
