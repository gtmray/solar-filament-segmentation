"""Inclusive recurring calendar windows, including leap days and year wrap."""

from datetime import date, timedelta


def month_days(start: str, end: str) -> set[str]:
    """Return month-days in an inclusive window, wrapping across New Year."""
    for value in (start, end):
        try:
            parsed = date.fromisoformat(f"2000-{value}")
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Window boundaries must be valid MM-DD dates"
            ) from error
        if parsed.strftime("%m-%d") != value:
            raise ValueError("Window boundaries must be valid MM-DD dates")
    days = {
        (date(2000, 1, 1) + timedelta(days=offset)).strftime("%m-%d")
        for offset in range(366)
    }
    if start <= end:
        return {day for day in days if start <= day <= end}
    return {day for day in days if day >= start or day <= end}


def yearly_windows(
    train_start: str, train_end: str, val_start: str, val_end: str
) -> tuple[set[str], set[str]]:
    """Return disjoint training and validation month-days or reject overlap."""
    train = month_days(train_start, train_end)
    val = month_days(val_start, val_end)
    if train & val:
        raise ValueError("Yearly training and validation windows overlap")
    return train, val
