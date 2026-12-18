"""Offline startup and trading main-flow checks using simulated exchange I/O."""

import logging


import threading


from types import SimpleNamespace


from unittest.mock import Mock


import pandas as pd


import pytest


from trade.core.protocol import ActionType, PositionView, Signal, TradeIntent


from trade.core.strategy_base import StrategyBase


from trade.runner import live_runner
from test.regression.test_bitget_venue import credentials, venue_factory


INTERVAL_MS = 900_000


OPEN_TIME_MS = 1_788_786_000_000


class RecordingStrategy(StrategyBase):
    def __init__(self):
        super().__init__(INTERVAL_MS)
        self.observations = []
        self.failure = None

    def _process(self, state):
        self.observations.append(state)
        if self.failure is not None:
            raise self.failure
        return TradeIntent(
            action=ActionType.NOOP if state.market.signal == Signal.INVALID else ActionType.OPEN,
            price=state.market.price,
            order_qty=1,
            target_dir=live_runner.PositionDir.POSITIVE,
        )


@pytest.fixture
def candle_runner(monkeypatch):
    def pipeline(strategy_id):
        return SimpleNamespace(
            enable=True,
            spec=SimpleNamespace(
                strategy_id=strategy_id,
                hash_id=strategy_id,
                account_id="shared-account",
                venue_config=SimpleNamespace(venue="mock"),
                base_define=SimpleNamespace(symbol="DOGEUSDT"),
            ),
            strategy=RecordingStrategy(),
            feature_factory=SimpleNamespace(generate=Mock(side_effect=lambda frame: frame)),
            venue=SimpleNamespace(
                get_current_state=Mock(return_value=PositionView()),
                get_account_equity=Mock(return_value=100),
                get_daily_reset_date=Mock(side_effect=lambda timestamp: timestamp.date()),
            ),
            _execute_intent=Mock(return_value=None),
            notifier=Mock(send=Mock(return_value=True)),
        )

    frame = pd.DataFrame([{"open_time_ms_utc": OPEN_TIME_MS, "close": 60000}])
    first, second = pipeline("first"), pipeline("second")
    group = live_runner.FeedGroup(
        market_config=SimpleNamespace(symbol="DOGEUSDT", interval="15m"),
        interval_ms=INTERVAL_MS,
        feed=SimpleNamespace(get_latest_data=Mock(return_value=frame)),
        required_bars=1,
        pipelines=[first, second],
        last_processed_candle_open_time_ms=OPEN_TIME_MS - INTERVAL_MS,
    )
    runner = object.__new__(live_runner.LiveRunner)
    runner.logger = logging.getLogger("test.live_runner")
    runner._closed = False
    runner._calculation_lock = threading.RLock()
    runner._account_execution = live_runner.AccountExecution(runner.logger)
    runner._failure_notifications = live_runner.ExecutionFailureNotifications("test-runner", runner.logger)
    runner._prediction_callback = None
    runner._prediction_trace = None
    runner._predict = Mock(side_effect=lambda pipeline, frame: frame.assign(pred=Signal.POSITIVE.value))
    monkeypatch.setattr(live_runner, "_prepare_market_frame", lambda frame, base_define: frame.copy())
    runner._process_event_async = runner._process_event

    def process_and_wait(event):
        result = runner._process_event_async(event)
        runner.wait_for_execution()
        return result

    runner._process_event = process_and_wait
    yield runner, group, first, second
    runner._account_execution.close()
    runner._failure_notifications.close()


def test_closed_candle_reaches_filled_exchange_order(candle_runner, venue_factory):
    runner, group, first, second = candle_runner
    second.enable = False
    first.venue = venue_factory()
    reports = []

    def execute(observation, intent, *, expired):
        assert not expired()
        report = first.venue.execute_action(intent)
        reports.append(report)
        return report

    first._execute_intent = execute
    assert runner._process_event(live_runner.RunnerEvent(
        live_runner.RunnerEventType.CLOSED_CANDLE, group, OPEN_TIME_MS,
    ))
    runner._predict.assert_called_once()
    assert len(reports) == 1
    assert reports[0].status == "filled"
    assert reports[0].filled_quantity == 1
    assert len(first.venue.session.orders) == 1


@pytest.mark.parametrize("failure", ["rejected", "precheck", "async", "partial", "exception", "unknown", "expired"])
def test_closed_candle_order_failure_notifies_telegram_without_tracing(candle_runner, failure):
    from datetime import datetime, timezone
    from trade.core.execution import ExecutionEvent, ExecutionFill, ExecutionOrder, ExecutionReport

    runner, group, first, second = candle_runner
    second.enable = False
    now = datetime.now(timezone.utc)
    child = ExecutionOrder(1.0, order_id="failed-child", client_order_id="client-1", status="rejected")
    report = ExecutionReport(
        side="buy", requested_quantity=1.0, decision_price=100.0, decision_at_utc=now,
        bid=100.0, ask=100.0, spread_pct=0.0, execution_id="execution-1",
        status="rejected", reason="NOT_ENOUGH_MONEY", orders=(child,),
    )
    if failure == "precheck":
        report = live_runner.replace(report, orders=(), submitted_quantity=0.0, reason="margin_precheck_failed")
    elif failure == "async":
        report = live_runner.replace(report, status="accepted", reason="",
            orders=(live_runner.replace(child, status="accepted"),))
    elif failure == "partial":
        report = live_runner.replace(report, status="partially_filled", requested_quantity=2.0,
            submitted_quantity=2.0, fills=(ExecutionFill(100.0, 1.0),),
            orders=(ExecutionOrder(1.0, order_id="filled-child", status="filled"), child))
    elif failure == "expired":
        report = live_runner.replace(report, status="expired", reason="Order expired",
            orders=(live_runner.replace(child, status="expired"),))
    elif failure == "unknown":
        report = None
    if failure == "exception":
        first._execute_intent = Mock(side_effect=ConnectionError("Transport lost"))
    else:
        first._execute_intent = Mock(return_value=report)

    if failure == "async":
        first.venue.activate_execution_updates = lambda execution_id: runner._record_execution_event(
            first, ExecutionEvent(execution_id=execution_id, status="rejected", event_at_utc=now,
                order_role="entry", side="buy", order_id="failed-child", client_order_id="client-1",
                submitted_quantity=1.0, reason="NOT_ENOUGH_MONEY"))
    assert runner._process_event(live_runner.RunnerEvent(
        live_runner.RunnerEventType.CLOSED_CANDLE, group, OPEN_TIME_MS,
    ))
    if failure in {"rejected", "partial", "async"}:
        event = ExecutionEvent(execution_id="execution-1", status="rejected", event_at_utc=now,
            order_role="entry", side="buy", order_id="failed-child", client_order_id="client-1",
            submitted_quantity=1.0, reason="NOT_ENOUGH_MONEY")
        runner._record_execution_event(first, event)
        runner._record_execution_event(first, event)
    runner._failure_notifications.close()
    first.notifier.send.assert_called_once()
    message = first.notifier.send.call_args.args[0]
    assert "event=order_execution_failed" in message
    assert "strategy_id=first" in message
    if failure in {"rejected", "partial", "async"}:
        assert "NOT_ENOUGH_MONEY" in message
        assert "order_id=failed-child" in message


def test_shared_crypto_startup_to_orders_and_restart(tmp_path, monkeypatch):
    """Three strategies trade the same contract and restore their independent books."""
    from decimal import Decimal
    from trade.account.manager import CryptoAccountManager, now_ms
    from trade.venue.live.account_identity import resolve_crypto_account_id
    from trade.venue.live.binance.binance_venue import BinanceVenue
    from trade.account.venue import LogicalVenue
    from trade.recording.archive import Source
    from trade.recording.history_records import equity, fill, position, positions

    from trade.account import bnb
    from trade.venue.live.binance.history import normalize

    def minute_close(url, params, timeout):
        minute = params["startTime"]
        assert minute == fills[0].created_ms // 60_000 * 60_000 - 60_000
        return SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: [[minute, 0, 0, 0, "500", 0, minute + 59_999]])

    monkeypatch.setattr(bnb.requests, "get", minute_close)
    history_reads = []
    fills = []
    active = set()
    wallets = ["10000"]
    held = []
    symbol = "BTCUSDT"
    (tmp_path / "hmac_api_key").write_text("simulated-key\n", encoding="utf-8")

    leverage = [5]
    requests = []

    class Exchange:
        _user_stream_enabled = True
        user_stream_connected = True
        managed = True
        _handle_user_stream_event = BinanceVenue._handle_user_stream_event

        def _record_user_stream_execution(self, payload, order):
            pass

        ensure_leverage = BinanceVenue.ensure_leverage
        _current_leverage = BinanceVenue._current_leverage

        def _request(self, method, path, params, *, signed):
            assert signed and params["symbol"] == symbol
            requests.append(method)
            if method == "GET":
                assert path == "/fapi/v1/symbolConfig"
                return [{"symbol": symbol, "leverage": str(leverage[0])}]
            assert method == "POST" and path == "/fapi/v1/leverage"
            leverage[0] = params["leverage"]
            return params

        def __init__(self, name):
            self.symbol = symbol
            self.logger = logging.getLogger(name)
            self.name = name

        def require_hedge_mode(self):
            pass

        def managed_orders(self):
            return {cid: cid for cid in active}

        def managed_client_id(self, role, execution_id):
            return f"{self.name}-{role}-{execution_id}"

        def managed_submit(self, role, side, quantity, cid, trigger):
            if trigger:
                active.add(cid)
                return cid, {}
            price = {"a": 60000, "b": 62000, "c": 63000}[self.name] if role == "open" else 63000
            order_id = str(len(fills) + 1)
            asset, charge = ("BNB", "0.001") if self.name == "a" and role == "open" else ("USDT", "0")
            fills.append(
                fill(
                    order_id,
                    now_ms(),
                    symbol,
                    order_id,
                    "buy" if (role == "open") == (side == "long") else "sell",
                    role,
                    price,
                    quantity,
                    quantity * price,
                    0,
                    [{"asset": asset, "amount": str(-Decimal(charge))}],
                    "taker",
                )
            )
            record = fills[-1]
            event = {
                "e": "ORDER_TRADE_UPDATE",
                "T": record.created_ms,
                "o": {
                    "s": symbol, "i": order_id, "c": cid, "t": order_id, "T": record.created_ms,
                    "x": "TRADE", "X": "FILLED", "ps": side.upper(), "S": record.payload["side"].upper(),
                    "L": str(price), "l": str(quantity), "z": str(quantity), "m": False,
                    "rp": "150" if role == "close" else "0", "n": charge, "N": asset,
                },
            }
            pipelines[0].venue._handle_user_stream_event(event)
            return order_id, {"orderId": order_id}

        def managed_cancel(self, cid, oid):
            assert cid.startswith(self.name + "-")
            active.remove(cid)

        def records(self, stream, start, end):
            history_reads.append(stream)
            return [r for r in fills if r.stream == stream and start <= r.created_ms <= end]

        def snapshot(self, stream):
            if stream == "positions":
                return positions(now_ms(), held)
            return equity(now_ms(), wallets[0], 0, wallets[0])

    def make_pipeline(name):
        spec = SimpleNamespace(
            strategy_id=name,
            broker_config=SimpleNamespace(initial_equity=3000, leverage=10.0),
            venue_config=SimpleNamespace(venue="binance", path=tmp_path),
            capital_transfers=(),
            account_id=resolve_crypto_account_id("binance", tmp_path),
        )
        return SimpleNamespace(spec=spec, venue=Exchange(name))

    pipelines = [make_pipeline(name) for name in "abc"]
    assert {p.spec.account_id for p in pipelines} == {
        BinanceVenue.get_execution_account_id(SimpleNamespace(api_key="simulated-key"))
    }
    monkeypatch.setattr(Source, "client", lambda self, session: pipelines[0].venue)
    manager = CryptoAccountManager(tmp_path, pipelines)
    manager.initialize()
    pipelines[1].spec.broker_config.leverage = 7
    with pytest.raises(ValueError, match="Conflicting leverage"):
        live_runner.LiveRunner._sync_startup_leverage([manager])
    assert not requests
    pipelines[1].spec.broker_config.leverage = 10
    live_runner.LiveRunner._sync_startup_leverage([manager])
    assert requests == ["GET", "POST", "GET"] and leverage == [10]
    a, b, c = [LogicalVenue(manager, sid) for sid in "abc"]

    def row(side, size, cost):
        return position(symbol, side, size, cost, 63000, 0, 10, None)

    history_reads.clear()
    held.append(row("long", "0.1", 60000))
    a.submit_order(0.1, True, 0.02, 0.05, execution_id="first")
    assert a.account.pending_fees and a.account.quantity == Decimal("0.1")
    manager.bnb.settle()
    assert a.account.balance == Decimal("2999.5") and manager.unallocated == Decimal("1000.5")
    assert manager.events.wallet == Decimal("10000")
    held[0] = row("long", "0.4", 61500)
    b.submit_order(0.3, True, 0.02, 0.05, execution_id="second")
    held.append(row("short", "0.2", 63000))
    c.submit_order(0.2, False, 0.02, 0.05, execution_id="third")
    assert len(active) == 6
    assert c.get_current_state().dir == live_runner.PositionDir.NEGATIVE
    held[0] = row("long", "0.3", 61500)
    wallets[0] = "10150"
    a.close_position(execution_id="exit")
    assert not history_reads
    manager.events.check()
    assert not history_reads
    assert len(active) == 4
    assert a.account.balance == Decimal("3299.5")
    assert b.account.cost == Decimal(62000)
    assert b.account.equity == Decimal(3300)
    assert manager.unallocated == Decimal("1000.5")
    manager.close()

    wallets[0] = "10100"
    for asset, kind, amount in (("USDT", "COIN_SWAP_WITHDRAW", "-50"), ("BNB", "COIN_SWAP_DEPOSIT", "0.1")):
        fills.append(normalize("bills", {
            "time": now_ms(), "incomeType": kind, "asset": asset, "tranId": "123", "income": amount,
        }))
    pipelines[0].spec.broker_config.initial_equity = 10000
    pipelines[0].spec.capital_transfers = ({"reference": "release", "amount": -110},)
    pipelines[1].spec.enable = False
    manager = CryptoAccountManager(tmp_path, pipelines)
    manager.initialize()
    live_runner.LiveRunner._sync_startup_leverage([manager])
    assert requests == ["GET", "POST", "GET", "GET"]
    manager.refresh()
    manager.bnb.settle()
    assert manager.accounts["a"].initial == 3000
    assert manager.accounts["a"].balance == Decimal("3189.5")
    assert abs(manager.accounts["a"].equity / manager.accounts["a"].units - Decimal("3299.5") / 3000) < Decimal("1e-24")
    assert manager.accounts["b"].quantity == Decimal("0.3")
    assert manager.unallocated == Decimal("1060.5")
    manager.close()
