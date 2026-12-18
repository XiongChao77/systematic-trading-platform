"""Read-only Bybit V5 unified wallet and linear contract history."""

from decimal import Decimal
import hashlib
import hmac
import time
from urllib.parse import urlencode

import requests

from trade.recording.history_records import bill, equity, fill, order, position, positions


class BybitHistory:
    def __init__(self, session, directory, symbols):
        self.session = session
        self.key = (directory / "hmac_api_key").read_text().strip()
        self.secret = (directory / "hmac_secret").read_text().strip().encode()

    def get(self, path, **params):
        query = urlencode(params)
        for delay in (0.15, 1, 3):
            time.sleep(delay)
            stamp = str(time.time_ns() // 1_000_000)
            message = stamp + self.key + "10000" + query
            headers = {"X-BAPI-API-KEY": self.key, "X-BAPI-TIMESTAMP": stamp,
                       "X-BAPI-RECV-WINDOW": "10000",
                       "X-BAPI-SIGN": hmac.new(self.secret, message.encode(), hashlib.sha256).hexdigest()}
            try:
                response = self.session.get(f"https://api.bybit.com/v5/{path}?{query}", headers=headers,
                                            timeout=15, allow_redirects=False)
                if response.status_code == 429 or response.status_code >= 500:
                    continue
                data = response.json()
            except (requests.RequestException, ValueError):
                continue
            if data["retCode"] == 0:
                return data
            if data["retCode"] != 10006:
                raise RuntimeError(f"Bybit {path} failed with code {data['retCode']}")
        raise RuntimeError(f"Bybit {path} failed after retries")

    def pages(self, path, **params):
        seen = set()
        while True:
            result = self.get(path, **params)["result"]
            yield from result["list"]
            cursor = result.get("nextPageCursor")
            if not cursor:
                return
            if cursor in seen:
                raise ValueError(f"Bybit {path} returned a repeated cursor")
            seen.add(cursor)
            params["cursor"] = cursor

    def records(self, stream, start, end):
        params = dict(startTime=start, endTime=end)
        if stream == "bills":
            rows = self.pages("account/transaction-log", accountType="UNIFIED", currency="USDT",
                              limit=50, **params)
        elif stream == "fills":
            rows = self.pages("execution/list", category="linear", limit=100, **params)
        else:
            rows = self.pages("order/history", category="linear", limit=50, **params,
                              orderFilter="StopOrder" if stream == "conditional_orders" else "Order")
        for row in rows:
            if stream != "bills" and not row["symbol"].endswith("USDT"):
                continue
            if stream == "fills" and row["execType"] in {"Funding", "Settle"}:
                continue
            yield normalize(stream, row)

    def snapshot(self, stream):
        if stream == "equity":
            result = self.get("account/wallet-balance", accountType="UNIFIED", coin="USDT")
            wallet, = result["result"]["list"]
            coin, = [c for c in wallet["coin"] if c["coin"] == "USDT"]
            return equity(result["time"], coin["equity"], coin["unrealisedPnl"],
                          coin.get("availableToWithdraw"), coin["walletBalance"])
        rows = list(self.pages("position/list", category="linear", settleCoin="USDT", limit=200))
        return positions(time.time_ns() // 1_000_000, (
            position(r["symbol"], "long" if r["side"] == "Buy" else "short", r["size"],
                     r["avgPrice"], r["markPrice"], r["unrealisedPnl"], r.get("leverage"),
                     r.get("liqPrice")) for r in rows if Decimal(r["size"])
        ))


def normalize(stream, r):
    if stream == "bills":
        name = r["type"]
        if name.startswith(("TRANSFER_", "DEPOSIT", "WITHDRAW")):
            kind = "transfer"
        elif name == "SETTLEMENT":
            kind = "funding"
        elif name in {"TRADE", "ADL", "DELIVERY", "LIQUIDATION", "BUST_TRADE"}:
            kind = "trade"
        else:
            kind = "unknown"
        fee = -Decimal(r.get("fee") or "0")
        value = Decimal(r["change"]) - fee
        row = bill(r["id"], r["transactionTime"], kind, value, fee, r.get("cashBalance"),
                    r["currency"], r.get("symbol"), r.get("orderId"), r.get("tradeId"))
        if kind == "funding" and r.get("side") in ("Buy", "Sell"):
            row.payload["direction"] = "long" if r["side"] == "Buy" else "short"
        return row
    if stream == "fills":
        fees = [{"asset": r.get("feeCurrency") or "USDT", "amount": str(-Decimal(r["execFee"]))}]
        closed = Decimal(r.get("closedSize") or "0") > 0
        return fill(r["execId"], r["execTime"], r["symbol"], r["orderId"], r["side"],
                    "close" if closed else "open", r["execPrice"], r["execQty"], r["execValue"],
                    r.get("execPnl") if closed else 0, fees, "maker" if r["isMaker"] else "taker")
    direction = {1: "long", 2: "short"}.get(int(r.get("positionIdx") or 0), "both")
    name = r.get("stopOrderType") or r["orderType"]
    kind = {"TakeProfit": "take_profit", "PartialTakeProfit": "take_profit",
            "StopLoss": "stop_loss", "PartialStopLoss": "stop_loss",
            "TrailingStop": "trailing_stop", "Stop": "conditional"}.get(name, name)
    status = {"Cancelled": "canceled", "Deactivated": "canceled", "Untriggered": "new",
              "PartiallyFilled": "partially_filled"}.get(r["orderStatus"], r["orderStatus"])
    return order(r["orderId"], r["createdTime"], r.get("updatedTime"), r["symbol"], r.get("orderLinkId"),
                 r["side"], direction, kind, status, r["qty"], r["price"],
                 r.get("cumExecQty"), r.get("avgPrice"), trigger=r.get("triggerPrice"),
                 conditional=stream == "conditional_orders")
