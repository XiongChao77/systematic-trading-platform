"""Translate a cTrader symbol's trading calendar into UTC boundaries."""

from datetime import date, datetime, time, timedelta, timezone
from threading import Lock
from time import monotonic
from zoneinfo import ZoneInfo


WEEK_SECONDS = 7 * 86400


class MarketCalendar:
    def __init__(self, symbol):
        self._snapshot = (monotonic(), symbol)
        self._lock = Lock()

    def refresh(self, load, *, max_age):
        if monotonic() - self._snapshot[0] < max_age:
            return
        with self._lock:
            if monotonic() - self._snapshot[0] >= max_age:
                symbol = load()
                self._snapshot = (monotonic(), symbol)

    def seconds_remaining(self):
        return seconds_until_close(self._snapshot[1], datetime.now(timezone.utc))


def seconds_until_close(symbol, now: datetime) -> float:
    """Return zero while closed and infinity for a market without a future close."""
    if not symbol.schedule or not symbol.scheduleTimeZone:
        raise ValueError("cTrader symbol is missing its weekly trading calendar")
    zone = ZoneInfo(symbol.scheduleTimeZone)
    local_date = now.astimezone(zone).date()
    sunday = local_date - timedelta(days=(local_date.weekday() + 1) % 7)

    intervals: list[tuple[int, int]] = []
    for session in sorted(symbol.schedule, key=lambda item: item.startSecond):
        start, end = session.startSecond, session.endSecond
        if not 0 <= start < end <= WEEK_SECONDS:
            raise ValueError("cTrader symbol has an invalid trading interval")
        if intervals and start <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(end, intervals[-1][1]))
        else:
            intervals.append((start, end))

    remaining = float("inf")
    if intervals != [(0, WEEK_SECONDS)]:
        week_start = datetime.combine(sunday, time.min, zone)
        for start, end in intervals:
            start_at = (week_start + timedelta(seconds=start)).astimezone(timezone.utc)
            end_at = (week_start + timedelta(seconds=end)).astimezone(timezone.utc)
            if start_at <= now < end_at:
                if end == WEEK_SECONDS and intervals[0][0] == 0:
                    end_at = (
                        week_start + timedelta(seconds=WEEK_SECONDS + intervals[0][1])
                    ).astimezone(timezone.utc)
                remaining = (end_at - now).total_seconds()
                break
        else:
            return 0.0

    for holiday in symbol.holiday:
        holiday_zone = ZoneInfo(holiday.scheduleTimeZone)
        holiday_date = date(1970, 1, 1) + timedelta(days=holiday.holidayDate)
        start_second = holiday.startSecond if holiday.HasField("startSecond") else 0
        end_second = holiday.endSecond if holiday.HasField("endSecond") else 86400
        if not 0 <= start_second < end_second <= 86400:
            raise ValueError("cTrader symbol has an invalid holiday interval")
        if holiday.isRecurring:
            year = now.astimezone(holiday_zone).year
            years = range(year - 1, year + 9)
        else:
            years = (holiday_date.year,)
        for year in years:
            try:
                day = holiday_date.replace(year=year)
            except ValueError:
                # A recurring February 29 holiday applies only in leap years.
                continue
            midnight = datetime.combine(day, time.min, holiday_zone)
            start_at = (midnight + timedelta(seconds=start_second)).astimezone(timezone.utc)
            end_at = (midnight + timedelta(seconds=end_second)).astimezone(timezone.utc)
            if start_at <= now < end_at:
                return 0.0
            if now < start_at:
                remaining = min(remaining, (start_at - now).total_seconds())
    return remaining
