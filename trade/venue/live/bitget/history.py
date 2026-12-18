"""Read-only Bitget Classic futures history."""

import base64
from decimal import Decimal
import hashlib
import hmac
import time
from urllib.parse import urlencode

import requests

from trade.recording.history_records import bill, equity, fill, order, position, positions

ENDPOINTS = {
    "bills": ("account/bill", "bills", {}),
    "orders": ("order/orders-history", "entrustedList", {}),
    "fills": ("order/fill-history", "fillList", {}),
    **{
        plan: ("order/orders-plan-history", "entrustedList", {"planType": plan})
        for plan in ("normal_plan", "track_plan", "profit_loss")
    },
}


class BitgetHistory:
    def __init__(self, session, directory, symbols):
        self.session = session
        self.key, self.secret, self.passphrase = [
            (directory / name).read_text(encoding="utf-8").strip()
            for name in ("apikey", "secret_key", "passphrase")
        ]
        self.secret = self.secret.encode()

    def get(self, endpoint, **params):
        path = "/api/v2/mix/" + endpoint + "?" + urlencode(
            {"productType": "USDT-FUTURES", **params}
        )
        for delay in (0.2, 1, 3):
            time.sleep(delay)
            stamp = str(time.time_ns() // 1_000_000)
            signature = base64.b64encode(
                hmac.new(self.secret, (stamp + "GET" + path).encode(), hashlib.sha256).digest()
            ).decode()
            headers = {
                "ACCESS-KEY": self.key, "ACCESS-TIMESTAMP": stamp,
                "ACCESS-SIGN": signature, "ACCESS-PASSPHRASE": self.passphrase,
            }
            try:
                response = self.session.get(
                    "https://api.bitget.com" + path, headers=headers,
                    timeout=15, allow_redirects=False,
                )
                if response.status_code == 429 or response.status_code >= 500:
                    continue
                result = response.json()
            except (requests.RequestException, ValueError):
                continue
            if result.get("code") == "00000":
                return result
            if result.get("code") != "429":
                raise RuntimeError(f"{endpoint}: Bitget code {result.get('code')}")
        raise RuntimeError(f"{endpoint}: request failed after retries")

    def pages(self, endpoint, list_key, start, end, extra):
        cursors = set()
        params = dict(startTime=start, endTime=end, limit=100, **extra)
        while True:
            data = self.get(endpoint, **params)["data"]
            rows = data[list_key] or []
            if not rows:
                return
            yield from rows
            cursor = data.get("endId")
            if not cursor and len(rows) < 100:
                return
            if not cursor or cursor in cursors:
                raise RuntimeError(f"{endpoint}: invalid pagination cursor")
            cursors.add(cursor)
            params["idLessThan"] = cursor

    def records(self, stream, start, end):
        sources = ("normal_plan", "track_plan", "profit_loss") if stream == "conditional_orders" else (stream,)
        for name in sources:
            endpoint, list_key, extra = ENDPOINTS[name]
            for row in self.pages(endpoint, list_key, start, end, extra):
                yield normalize(stream, row)

    def snapshot(self, stream):
        endpoint = "account/accounts" if stream == "equity" else "position/all-position"
        result = self.get(endpoint)
        return snapshot(stream, result["requestTime"], result["data"])


def snapshot(stream, stamp, rows):
    if stream == "equity":
        asset, = [row for row in rows if row["marginCoin"] == "USDT"]
        return equity(stamp, asset["accountEquity"], asset["unrealizedPL"], asset["available"])
    return positions(stamp, (
        position(r["symbol"], r["holdSide"], r["total"], r["openPriceAvg"], r["markPrice"],
                 r["unrealizedPL"], r["leverage"], r.get("liquidationPrice")) for r in rows
    ))


def normalize(stream, r):
    if stream == "bills":
        name = r["businessType"]
        if name.startswith(("trans_from_", "trans_to_")):
            kind = "transfer"
        elif name == "contract_settle_fee":
            kind = "funding"
        elif name in {"open_long", "open_short", "close_long", "close_short", "buy", "sell",
                      "force_close_long", "force_close_short", "force_buy", "force_sell",
                      "delivery_long", "delivery_short", "adl_close_long", "adl_close_short"}:
            kind = "trade"
        else:
            kind = "unknown"
        return bill(r["billId"], r["cTime"], kind, r.get("amount") or 0, r.get("fee") or 0,
                    r["balance"], r["coin"], r.get("symbol"), r.get("orderId"), r.get("tradeId"))
    if stream == "fills":
        fees = [{"asset": f["feeCoin"], "amount": str(Decimal(f["totalFee"]))}
                for f in r.get("feeDetail") or []]
        return fill(r["tradeId"], r["cTime"], r["symbol"], r["orderId"], r["side"],
                    r["tradeSide"], r["price"], r["baseVolume"], r["quoteVolume"],
                    r["profit"], fees, r["tradeScope"])
    name = r.get("planType") or r["orderType"]
    kind = {"pos_loss": "stop_loss", "loss_plan": "stop_loss", "pos_profit": "take_profit",
            "profit_plan": "take_profit", "track_plan": "trailing_stop",
            "normal_plan": "conditional"}.get(name, name)
    status = r.get("planStatus") or r.get("status", "")
    status = {"cancelled": "canceled", "executed": "triggered", "live": "new",
              "not_trigger": "new", "fail_execute": "rejected"}.get(status, status)
    return order(r["orderId"], r["cTime"], r.get("uTime"), r["symbol"], r.get("clientOid"),
                 r["side"], r["posSide"], kind, status, r.get("size"), r.get("price"),
                 r.get("baseVolume"), r.get("priceAvg"), trigger=r.get("triggerPrice"),
                 conditional=stream == "conditional_orders", executed=r.get("executeOrderId"))
