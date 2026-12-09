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

    def seconds_remaining(self, *, max_break_seconds: float = 0):
        return seconds_until_close(
            self._snapshot[1], datetime.now(timezone.utc), max_break_seconds=max_break_seconds,
        )


def seconds_until_close(symbol, now: datetime, *, max_break_seconds: float = 0) -> float:
    """Return zero while closed, skipping qualifying breaks when finding the next close."""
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

    holidays = _holiday_closures(symbol, now)
    last_boundary = max((end for _, end in holidays), default=now)
    # Include a full year of weekly sessions to account for seasonal clock changes.
    horizon = last_boundary.astimezone(zone).date() + timedelta(days=370)
    close_at = None
    for open_at, end_at in _open_sessions(intervals, holidays, sunday, horizon, zone):
        if end_at <= now:
            continue
        if close_at is None:
            if open_at > now:
                return 0.0
        elif (open_at - close_at).total_seconds() > max_break_seconds:
            return (close_at - now).total_seconds()
        close_at = end_at if close_at is None else max(close_at, end_at)
    return float("inf") if close_at is not None else 0.0


def _holiday_closures(symbol, now):
    closures = []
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
            if end_at > now:
                closures.append((start_at, end_at))
    return sorted(closures)


def _open_sessions(intervals, holidays, sunday, horizon, zone):
    while sunday <= horizon:
        week_start = datetime.combine(sunday, time.min, zone)
        for start, end in intervals:
            open_at = (week_start + timedelta(seconds=start)).astimezone(timezone.utc)
            end_at = (week_start + timedelta(seconds=end)).astimezone(timezone.utc)
            for holiday_start, holiday_end in holidays:
                if holiday_end <= open_at:
                    continue
                if holiday_start >= end_at:
                    break
                if open_at < holiday_start:
                    yield open_at, holiday_start
                open_at = holiday_end
            if open_at < end_at:
                yield open_at, end_at
        sunday += timedelta(days=7)
