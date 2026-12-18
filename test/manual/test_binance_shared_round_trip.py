"""Manual Binance DOGEUSDT hedge-mode verification on the dedicated quant1 wallet."""

import argparse
from contextlib import ExitStack
from decimal import Decimal as D, ROUND_UP
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from uuid import uuid4

from trade.account.manager import CryptoAccountManager
from trade.venue.live.binance.binance_venue import BinanceVenue

SYMBOL = "DOGEUSDT"
ROOT = Path(__file__).resolve().parents[3]
KEYS = ROOT / "LiveTrading/binance/quant1"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


class CappedEntry(BinanceVenue):
    """Bound the actual quote cost of each opening fill, even during a price jump."""

    def _request(self, method, path, params=None, *, signed=False):
        if method == "POST" and path == "/fapi/v1/order" and params["side"] == "BUY":
            require(not self.sent and params["positionSide"] == "LONG", "Duplicate or unexpected entry")
            bid, ask = map(D, map(str, self.get_bid_ask()))
            require(0 < bid <= ask < bid * D("1.002"), "Quote unavailable or spread too wide")
            price = (ask * D("1.002") / self.price_tick).to_integral_value(rounding=ROUND_UP) * self.price_tick
            require(D("5.10") <= D(params["quantity"]) * price <= 10, "Entry outside approved range")
            self.sent = True
            params = dict(params, type="LIMIT", timeInForce="IOC", price=format(price, "f"))
        return super()._request(method, path, params, signed=signed)


def get(v, endpoint, **params):
    return v._request("GET", "/fapi/" + endpoint, params, signed=True)


def inventory(v):
    positions = [p for p in get(v, "v3/positionRisk") if D(p["positionAmt"])]
    regular = get(v, "v1/openOrders")
    plans = get(v, "v1/openAlgoOrders")
    return positions, regular, plans


def verify(v, expected):
    positions, regular, plans = inventory(v)
    require(not regular, "Unexpected regular order")
    require(all(p["symbol"] == SYMBOL and p["positionSide"] == "LONG" for p in positions), "Unexpected exposure")
    total = sum(D(p["positionAmt"]) for p in positions)
    require(total == sum(expected.values()), "Incorrect aggregate size")
    require(len(plans) == 2 * len(expected), "Incorrect number of protective orders")
    for owner, qty in expected.items():
        owned = [p for p in plans if owner._owns_client_order_id(p["clientAlgoId"])]
        require({p["orderType"] for p in owned} == {"STOP_MARKET", "TAKE_PROFIT_MARKET"}, "Missing protection")
        require(
            all(
                p["symbol"] == SYMBOL
                and p["positionSide"] == "LONG"
                and p["side"] == "SELL"
                and D(p["quantity"]) == qty
                and str(p.get("closePosition", False)).lower() == "false"
                for p in owned
            ),
            "Invalid protection size or side",
        )
    return dict(quantity=str(total), plans=sorted(str(p["algoId"]) for p in plans))


def cleanup(venues, known):
    v = venues[0]
    for attempt in range(3):
        try:
            positions, regular, plans = inventory(v)
            if not (positions or plans or regular):
                return
            for p in plans:
                if p["symbol"] == SYMBOL and any(a._owns_client_order_id(p["clientAlgoId"]) for a in venues):
                    v.managed_cancel(p["clientAlgoId"], p["algoId"])
            for p in positions:
                if p["symbol"] == SYMBOL and p["positionSide"] == "LONG":
                    size = D(p["positionAmt"])
                    require(0 < size <= known, "Unknown exposure, refusing to close")
                    v.managed_submit("close", "long", size, v.managed_client_id("close", uuid4().hex), None)
        except Exception as exc:
            print("Cleanup check:", type(exc).__name__, flush=True)
        time.sleep(0.4)
    require(not any(inventory(v)), "Manual reconciliation required")


def run(execute):
    os.umask(0o077)
    directory = ROOT / "quant_output/verification" / ("quant1-" + str(time.time_ns()))
    directory.mkdir(parents=True)
    tag = uuid4().hex[:8]
    with ExitStack() as stack:
        venues = []
        pipelines = []
        for suffix in ("a", "b"):
            sid = "verify" + tag + suffix
            v = CappedEntry(str(KEYS), SYMBOL, sid, managed=True, enable_user_stream=False, timeout=5)
            stack.callback(v.shutdown)
            v.sent = False
            venues.append(v)
            spec = SimpleNamespace(
                strategy_id=sid,
                account_id=v.get_execution_account_id(),
                venue_config=SimpleNamespace(venue="binance", path=KEYS),
                broker_config=SimpleNamespace(initial_equity=20),
                capital_transfers=(),
            )
            pipelines.append(SimpleNamespace(spec=spec, venue=v))
        first, second = venues
        require(not any(inventory(first)), "quant1 must be empty")
        manager = CryptoAccountManager(directory, pipelines)
        stack.callback(manager.close)
        manager.initialize()
        require(manager.real_equity >= 40, "Insufficient test balance")
        audit = dict(initial=str(manager.real_equity), steps=[])
        print("Preflight passed", directory, flush=True)
        if not execute:
            return
        sizes = [D(125), D(140)]
        expected = {}
        try:
            for index, v in enumerate(venues):
                pct = D("0.02") + D("0.01") * index
                manager.execute(v.magic, "open", sizes[index], uuid4().hex, "long", pct, pct)
                require(manager.accounts[v.magic].quantity == sizes[index], "Incomplete IOC fill")
                expected[v] = sizes[index]
                step = verify(first, expected)
                average = manager.accounts[v.magic].cost
                step.update(
                    action="open", size=str(sizes[index]), average=str(average), quote=str(average * sizes[index])
                )
                print(step, flush=True)
                audit["steps"].append(step)
            both = set(step["plans"])
            for v in venues:
                quantity = expected.pop(v)
                manager.execute(v.magic, "close", quantity, uuid4().hex)
                step = verify(first, expected)
                require(set(step["plans"]) <= both, "Remaining protection replaced")
                require(not manager.accounts[v.magic].quantity, "Logical position remained open")
                step.update(action="close", size=str(quantity))
                print(step, flush=True)
                audit["steps"].append(step)
        finally:
            cleanup(venues, sum(q for v, q in zip(venues, sizes) if v.sent))
            verify(first, {})
            print("Verified flat and no outstanding orders", flush=True)
        manager.refresh()
        audit.update(
            final=str(manager.real_equity),
            unallocated=str(manager.unallocated),
            balances=[str(manager.accounts[v.magic].balance) for v in venues],
        )
        (directory / "result.json").write_text(json.dumps(audit, indent=2))
        print(audit["final"], audit["balances"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    run(parser.parse_args().execute)
