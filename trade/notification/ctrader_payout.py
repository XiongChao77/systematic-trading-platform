"""Check account-level payout thresholds independently of the trading feed."""

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
import threading

from trade.venue.live.ctrader.ctrader_venue import CTraderRequestError, CTraderVenue


class CTraderPayoutReminder:
    CHECK_INTERVAL_SECONDS = 60
    MIN_ACCOUNT_DAYS = 14
    PROFIT_THRESHOLD = Decimal("0.03")

    def __init__(self, pipelines, output_dir, logger):
        self.logger = logger
        self.state_dir = Path(output_dir) / "payout_notifications" if output_dir else None
        self.accounts = {}
        self.account_markets = {}
        self.sent = set()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="ctrader-payout", daemon=True)
        conflicting_accounts = set()
        for pipeline in pipelines:
            venue = pipeline.venue
            if not isinstance(venue, CTraderVenue):
                continue
            key = f"{venue.api.environment}-{venue.account_id}"
            self.account_markets.setdefault(key, []).append(venue)
            if pipeline.spec.venue_config.stage != "account":
                continue
            existing = self.accounts.get(key)
            if existing is not None and (
                existing.spec.broker_config.initial_equity != pipeline.spec.broker_config.initial_equity
                or existing.venue.firm != venue.firm
            ):
                conflicting_accounts.add(key)
            if existing is None or existing.notifier is None:
                self.accounts[key] = pipeline

        for key in conflicting_accounts:
            self.accounts.pop(key)
            self.logger.error("Conflicting cTrader payout account configuration | account=%s", key)
        for key, pipeline in tuple(self.accounts.items()):
            if pipeline.venue.account_registered_at_utc is None or pipeline.notifier is None:
                del self.accounts[key]
                self.logger.warning(
                    "cTrader payout reminder unavailable | account=%s registration_available=%s notifier_available=%s",
                    key, pipeline.venue.account_registered_at_utc is not None, pipeline.notifier is not None,
                )

    def start(self):
        if self.accounts:
            self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:
            self.thread.join()

    def _check(self, key, pipeline):
        marker = self.state_dir / f"{key}.sent" if self.state_dir is not None else None
        if marker is not None and marker.exists():
            return
        if key not in self.sent:
            venue = pipeline.venue
            now = datetime.now(timezone.utc)
            today = venue.get_firm_daily_reset_date(now, venue.firm)
            created = venue.get_firm_daily_reset_date(venue.account_registered_at_utc, venue.firm)
            if (today - created).days < self.MIN_ACCOUNT_DAYS:
                return
            if all(market.market_is_scheduled_closed() for market in self.account_markets[key]):
                return

            initial = Decimal(str(pipeline.spec.broker_config.initial_equity))
            try:
                balance = Decimal(str(venue.get_realized_account_balance()))
            except CTraderRequestError as exc:
                if exc.error_code != "CANT_ROUTE_REQUEST":
                    raise
                return
            profit = (balance - initial) / initial
            if profit <= self.PROFIT_THRESHOLD or self.stop.is_set():
                return
            if not pipeline.notifier.send(
                "\u8d26\u6237\u5df2\u8fbe\u5230payout\u6761\u4ef6"
                f"\n{venue.firm.value.upper()} {venue.trader_login} | {profit:.2%}"
            ):
                self.logger.warning("cTrader payout notification failed | account=%s", key)
                return
            self.sent.add(key)
        if marker is not None:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            marker.touch()

    def _run(self):
        while not self.stop.is_set():
            for key, pipeline in self.accounts.items():
                if self.stop.is_set():
                    break
                try:
                    self._check(key, pipeline)
                except Exception:
                    self.logger.exception("cTrader payout check failed | account=%s", key)
            self.stop.wait(self.CHECK_INTERVAL_SECONDS)
