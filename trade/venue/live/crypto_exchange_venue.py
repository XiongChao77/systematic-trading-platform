"""USDT hedge-mode operations used by the logical account execution layer."""

from abc import abstractmethod
from trade.core.venue_base import VenueBase


class SubmissionRejected(RuntimeError):
    """The exchange explicitly rejected a request before any execution."""


class PostOnlyRejected(SubmissionRejected):
    """A passive order would have crossed the spread."""


class CryptoExchangeVenue(VenueBase):
    def require_hedge_mode(self):
        if not self.hedge_mode:
            raise ValueError(f"Enable hedge mode before starting {self.symbol}")

    def notify_account_change(self):
        event = getattr(self, "account_changed", None)
        if event is not None:
            event.set()

    @abstractmethod
    def managed_client_id(self, role, execution_id):
        """Create a strategy-owned exchange request identifier."""

    @abstractmethod
    def managed_orders(self):
        """Map pending client IDs to exchange IDs for this symbol."""

    @abstractmethod
    def managed_submit(self, role, direction, quantity, client_id, trigger):
        """Submit one quantity-limited order and return its ID and native response."""

    @abstractmethod
    def managed_cancel(self, client_id, order_id):
        """Cancel one protection by its persisted identity."""
