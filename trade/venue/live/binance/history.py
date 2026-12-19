"""Read-only Binance USD-M REST history."""

from decimal import Decimal
import hashlib
import hmac
import time
from urllib.parse import urlencode

import requests

from trade.recording.history_records import bill, equity, fill, order, position, positions
from trade.venue.live.binance.binance_venue import BinanceVenue


class BinanceHistory:
    requires_symbols = True
    paths = {"bills": "income", "orders": "allOrders", "fills": "userTrades",
             "conditional_orders": "allAlgoOrders"}

    def __init__(self, session, directory, symbols):
        self.session = session
        self.symbols = set(symbols)
        self.key = BinanceVenue._load_first(directory, BinanceVenue.API_KEY_FILES)
        self.secret = BinanceVenue._load_first(directory, BinanceVenue.API_SECRET_FILES).encode()

    def get(self, path, **params):
        for delay in (0, 1, 3):
            if delay:
                time.sleep(delay)
            query = urlencode(dict(**params, recvWindow=10000, timestamp=time.time_ns() // 1_000_000))
            signature = hmac.new(self.secret, query.encode(), hashlib.sha256).hexdigest()
            try:
                response = self.session.get(
                    f"https://fapi.binance.com/fapi/{path}?{query}&signature={signature}",
                    headers={"X-MBX-APIKEY": self.key}, timeout=15, allow_redirects=False,
                )
                if response.status_code == 429 or response.status_code >= 500:
                    continue
                data = response.json()
            except (requests.RequestException, ValueError):
                continue
            if response.status_code != 200 or isinstance(data, dict) and "code" in data:
                raise RuntimeError(f"Binance {path} failed with HTTP {response.status_code}")
            return data
        raise RuntimeError(f"Binance {path} failed after retries")

    def pages(self, stream, start, end, **params):
        # Split full windows instead of paging by a timestamp shared by many fills.
        limit = 100 if stream == "conditional_orders" else 1000
        rows = self.get("v1/" + self.paths[stream], startTime=start, endTime=end, limit=limit, **params)
        if not isinstance(rows, list):
            raise ValueError(f"Invalid Binance {stream} response")
        if len(rows) < limit:
            yield from rows
        elif start == end:
            raise ValueError(f"Binance {stream} exceeded the page limit within one millisecond")
        else:
            middle = (start + end) // 2
            yield from self.pages(stream, start, middle, **params)
            yield from self.pages(stream, middle + 1, end, **params)

    def records(self, stream, start, end):
        if stream == "bills":
            for row in self.pages(stream, start, end):
                if (row.get("symbol") or "").endswith("USDT"):
                    self.symbols.add(row["symbol"])
                yield normalize(stream, row)
            return
        if not self.symbols:
            raise ValueError("Binance order and trade history requires a symbol")
        for symbol in sorted(self.symbols):
            for row in self.pages(stream, start, end, symbol=symbol):
                yield normalize(stream, row)

    def snapshot(self, stream):
        if stream == "equity":
            data = self.get("v3/account")
            asset, = [a for a in data["assets"] if a["asset"] == "USDT"]
            return equity(time.time_ns() // 1_000_000, asset["marginBalance"], asset["unrealizedProfit"],
                          asset["availableBalance"], asset["walletBalance"])
        rows = self.get("v3/positionRisk")
        items = []
        for r in rows:
            size = Decimal(r["positionAmt"])
            if size and r["symbol"].endswith("USDT"):
                items.append(position(r["symbol"], "long" if size > 0 else "short", size,
                                      r["entryPrice"], r["markPrice"], r["unRealizedProfit"],
                                      r.get("leverage"), r.get("liquidationPrice")))
        return positions(time.time_ns() // 1_000_000, items)


def normalize(stream, r):
    if stream == "bills":
        name = r["incomeType"]
        kind = {
            "COMMISSION": "fee", "REALIZED_PNL": "trade", "FUNDING_FEE": "funding",
            "TRANSFER": "transfer", "INTERNAL_TRANSFER": "transfer", "CROSS_COLLATERAL_TRANSFER": "transfer",
            "COIN_SWAP_WITHDRAW": "transfer", "COIN_SWAP_DEPOSIT": "transfer",
            "COMMISSION_REBATE": "fee", "INSURANCE_CLEAR": "trade", "FEE_RETURN": "fee",
        }.get(name, "unknown")
        value = r["income"]
        return bill(f"{name}:{r['tranId']}", r["time"], kind, 0 if kind == "fee" else value,
                    value if kind == "fee" else 0, None, r["asset"], r.get("symbol"), trade=r.get("tradeId"))
    if stream == "fills":
        side, direction = r["side"], r["positionSide"]
        closing = ((direction, side) in {("LONG", "SELL"), ("SHORT", "BUY")}
                   or Decimal(r["realizedPnl"]) != 0)
        fees = [{"asset": r["commissionAsset"], "amount": str(-Decimal(r["commission"]))}]
        return fill(r["id"], r["time"], r["symbol"], r["orderId"], side, "close" if closing else "open",
                    r["price"], r["qty"], r["quoteQty"], r["realizedPnl"], fees,
                    "maker" if r["maker"] else "taker")
    algo = stream == "conditional_orders"
    name = r["orderType"] if algo else r["type"]
    kind = {"STOP": "stop_loss", "STOP_MARKET": "stop_loss", "TAKE_PROFIT_MARKET": "take_profit",
            "TRAILING_STOP_MARKET": "trailing_stop"}.get(name, name)
    status = r["algoStatus"] if algo else r["status"]
    return order(r["algoId"] if algo else r["orderId"], r["createTime"] if algo else r["time"],
                 r.get("updateTime"), r["symbol"], r.get("clientAlgoId" if algo else "clientOrderId"),
                 r["side"], r["positionSide"], kind, "triggered" if status == "FINISHED" else status, r.get("quantity" if algo else "origQty"),
                 r.get("price"), r.get("executedQty"), r.get("avgPrice"),
                 trigger=r.get("triggerPrice" if algo else "stopPrice"), conditional=algo,
                 executed=r.get("actualOrderId"))
