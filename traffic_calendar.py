"""Shared Bengaluru workday calendar for the traffic reports and demo."""

from functools import cache

from holidays import India

import config

# Karnataka's general holidays in DPAR 16 HHL 2025, including the weekend dates in Note 1.
_KARNATAKA_2026 = frozenset({
    "2026-01-15", "2026-01-26", "2026-02-15", "2026-03-19", "2026-03-21",
    "2026-03-31", "2026-04-03", "2026-04-14", "2026-04-20", "2026-05-01",
    "2026-05-28", "2026-06-26", "2026-08-15", "2026-08-26", "2026-09-14",
    "2026-10-02", "2026-10-10", "2026-10-20", "2026-10-21", "2026-10-25",
    "2026-11-01", "2026-11-08", "2026-11-10", "2026-11-27", "2026-12-25",
})

# Karnataka's general holidays in DPAR 12 HHL 2026, Notification I and the weekend dates in Note 1.
_KARNATAKA_2027 = frozenset({
    "2027-01-15", "2027-01-26", "2027-03-06", "2027-03-10", "2027-03-26",
    "2027-04-07", "2027-04-14", "2027-04-18", "2027-05-01", "2027-05-09",
    "2027-05-17", "2027-06-16", "2027-08-15", "2027-09-04", "2027-09-29",
    "2027-10-02", "2027-10-09", "2027-10-10", "2027-10-15", "2027-10-28",
    "2027-10-30", "2027-11-01", "2027-11-16", "2027-12-25",
})


@cache
def _holiday_dates(year):
    if year == 2026:
        return _KARNATAKA_2026
    if year == 2027:
        return _KARNATAKA_2027
    return frozenset(day.isoformat() for day in India(subdiv="KA", years=year))


def is_holiday(day):
    iso = day.isoformat()
    if iso in config.WORKDAY_OVERRIDES:
        return not config.WORKDAY_OVERRIDES[iso]
    return iso in _holiday_dates(day.year)


def is_workday(day):
    iso = day.isoformat()
    if iso in config.WORKDAY_OVERRIDES:
        return config.WORKDAY_OVERRIDES[iso]
    return day.weekday() < 5 and not is_holiday(day)


def holiday_summary(days):
    closures = ", ".join(day.isoformat() for day in sorted(set(days)) if is_holiday(day))
    return f"Holidays and local closures in the data: {closures or 'none'}."
