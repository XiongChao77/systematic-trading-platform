"""Present a single strategy's ledger to the trading and dashboard protocols."""

from datetime import datetime, timezone, timedelta

from trade.account.ledger import number
from trade.core.dashboard_base import (
    AccountBalance,
    AccountDashboard,
    AccountPosition,
    PositionSide,
    DashboardSnapshot,
)
from trade.core.protocol import AccountView, ActionType, PositionDir, PositionView
from trade.core.venue_base import VenueBase


class LogicalVenue(VenueBase, AccountDashboard):
    def __init__(self, manager, strategy_id):
        self.manager = manager
        self.strategy_id = strategy_id
        self.adapter = manager.venues[strategy_id]
        self.symbol = self.adapter.symbol
        self.account_id = manager.key[1]
        self.logger = self.adapter.logger
        self.settled_account = None

    @property
    def account(self):
        account = self.manager.accounts.get(self.strategy_id)
        if account is None:
            if self.settled_account is None:
                raise RuntimeError(f"Inactive strategy route for {self.strategy_id}")
            return self.settled_account
        return account

    def get_account_equity(self):
        return float(self.account.equity)

    def get_current_state(self):
        account = self.account
        if not account.quantity:
            return PositionView()
        return PositionView(
            PositionDir.POSITIVE if account.quantity > 0 else PositionDir.NEGATIVE,
            float(abs(account.quantity)),
            float(account.cost),
        )

    def get_execution_state(self):
        with self.manager.lock:
            age = datetime.now(timezone.utc) - self.manager.updated
            if self.manager.events:
                self.manager.sync_events()
            elif (
                age >= timedelta(seconds=1)
                or not self.manager.reconciled
                or self.manager.changed.is_set()
                or self.manager.pending
            ):
                self.manager.refresh()
            if self.strategy_id in self.manager.pending:
                raise RuntimeError(f"Awaiting order reconciliation for {self.strategy_id}")
            return self.get_current_state(), AccountView(self.get_account_equity(), float(self.account.balance))

    def get_last_position_open_time(self):
        stamp = self.account.opened_ms
        return datetime.fromtimestamp(stamp / 1000, timezone.utc) if stamp else None

    def get_dashboard_balance(self):
        a = self.account
        return AccountBalance(float(a.balance), float(a.equity), None)

    def get_dashboard_position(self):
        a = self.account
        if not a.quantity:
            return None
        prices = self.manager.prices.get(self.strategy_id, {})
        return AccountPosition(
            self.symbol,
            PositionSide(a.direction),
            float(abs(a.quantity)),
            float(a.cost),
            float(a.mark),
            float(abs(a.quantity) * a.mark),
            float(a.equity - a.balance),
            None,
            None,
            None,
            opened_at=self.get_last_position_open_time(),
            stop_loss_price=float(prices["sl"]) if "sl" in prices else None,
            take_profit_price=float(prices["tp"]) if "tp" in prices else None,
        )

    def get_dashboard_snapshot(self):
        updated = self.manager.updated
        if not self.manager.reconciled or datetime.now(timezone.utc) - updated > timedelta(seconds=45):
            return DashboardSnapshot(
                errors=[{"component": "account", "message": "Waiting for account reconciliation"}]
            )
        return DashboardSnapshot(
            self.get_dashboard_balance(), self.get_dashboard_position(), True, True, updated, updated
        )

    def normalize_order_quantity(self, size):
        return self.adapter.normalize_order_quantity(size)

    def get_bid_ask(self):
        return self.adapter.get_bid_ask()

    def _build_execution_report(self, **kwargs):
        return self.adapter._build_execution_report(**kwargs)

    def submit_order(self, size, is_buy, stop_loss_pct=None, take_profit_pct=None, *, execution_id=None):
        return self.manager.execute(
            self.strategy_id,
            "open",
            number(size),
            execution_id,
            "long" if is_buy else "short",
            stop_loss_pct,
            take_profit_pct,
        )

    def execute_action(self, action):
        if (
            self.manager.key[0] == "binance"
            and action.action == ActionType.CLOSE
            and action.reason == "fixed_hold_expired"
        ):
            return self._execute_close(action, self.get_current_state(), self._close_expired, pass_quote=True)
        return super().execute_action(action)

    def _close_expired(self, size, execution_id, quote):
        return self.manager.execute(self.strategy_id, "close", number(size), execution_id, expiry_quote=quote)

    def close_position(self, size=None, execution_id=None):
        return self.manager.execute(
            self.strategy_id, "close", abs(self.account.quantity) if size is None else number(size), execution_id
        )

    def set_execution_event_callback(self, callback):
        self.adapter.set_execution_event_callback(callback)

    def reconcile_execution_events(self, since_utc):
        return self.adapter.reconcile_execution_events(since_utc)

    def shutdown(self):
        self.adapter.shutdown()
