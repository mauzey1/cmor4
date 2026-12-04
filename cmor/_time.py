"""Shared calendar arithmetic, time formatting, and writer time-axis helpers."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Sequence

import cftime
import numpy as np

if TYPE_CHECKING:
    from .axis import Axis


def decode_time_value(value: Any, units: Any, calendar: Any = "standard") -> Any | None:
    if np.issubdtype(np.asarray(value).dtype, np.datetime64):
        text = np.datetime_as_string(value, unit="s")
        return datetime.fromisoformat(text)
    if not units:
        return None
    units_text = normalize_time_units(str(units))
    if cftime is not None:
        try:
            return cftime.num2date(
                float(value),
                units_text,
                calendar=str(calendar or "standard"),
                only_use_cftime_datetimes=False,
                only_use_python_datetimes=False,
            )
        except Exception:
            pass
    match = re.match(
        r"^(days|hours|minutes|seconds) since (\d{1,4})-(\d{1,2})-(\d{1,2})",
        units_text,
    )
    if not match:
        return None
    unit, year, month, day = match.groups()
    base = datetime(int(year), int(month), int(day))
    numeric = float(value)
    if unit == "days":
        return base + timedelta(days=numeric)
    if unit == "hours":
        return base + timedelta(hours=numeric)
    if unit == "minutes":
        return base + timedelta(minutes=numeric)
    return base + timedelta(seconds=numeric)


def cftime_interval_days(
    values: np.ndarray, units: str, calendar: str
) -> np.ndarray | None:
    if " since " not in units:
        return None
    try:
        dates = cftime.num2date(
            values.astype("f8"),
            normalize_time_units(units),
            calendar=calendar or "standard",
            only_use_cftime_datetimes=False,
            only_use_python_datetimes=False,
        )
    except Exception:
        return None

    elapsed_days: list[float] = []
    for start, end in zip(dates[:-1], dates[1:]):
        seconds = elapsed_seconds(start, end)
        if seconds is None:
            return None
        elapsed_days.append(abs(seconds) / 86400.0)
    return np.asarray(elapsed_days, dtype="f8")


def elapsed_seconds(start: Any, end: Any) -> float | None:
    try:
        delta = end - start
    except TypeError:
        return None
    if hasattr(delta, "total_seconds"):
        return float(delta.total_seconds())
    days = getattr(delta, "days", None)
    seconds = getattr(delta, "seconds", 0)
    microseconds = getattr(delta, "microseconds", 0)
    if days is None:
        return None
    return float(days * 86400.0 + seconds + microseconds / 1.0e6)


_SPACE_RE = re.compile(r"\s+", re.ASCII)
_SINCE_RE = re.compile(r"(.*?\bsince)\b(.*)", re.IGNORECASE)


def is_reference_time_units(units: Any) -> bool:
    """Return whether *units* has the ``<unit> since <date>`` form."""

    return isinstance(units, str) and _SINCE_RE.match(units) is not None


def clean_time_units(units: str) -> str:
    """Return reference-time units in the form CMOR writes them.

    Whitespace is trimmed and each run of it becomes one space, and the
    words up to ``since`` are lowercased. The reference date and time after
    ``since`` are kept as given. Units without ``since`` are returned
    unchanged.
    """

    match = _SINCE_RE.match(_SPACE_RE.sub(" ", units).strip())
    if match is None:
        return units
    return match.group(1).lower() + match.group(2)


def table_time_units(units: str, table_units: str) -> str:
    """Return the units that time values given in *units* are written in.

    A table value such as ``"days since ?"`` sets the unit and leaves the
    reference date open, so the result keeps the reference date from
    *units* (``"hours since 2000-01-01"`` gives ``"days since 2000-01-01"``).
    A fully specified table value is returned as it is.
    """

    table_match = _SINCE_RE.match(clean_time_units(table_units))
    user_match = _SINCE_RE.match(clean_time_units(units))
    if table_match is None or user_match is None:
        return units
    if table_match.group(2).strip() != "?":
        return clean_time_units(table_units)
    table_unit = table_match.group(1)[: -len("since")]
    return f"{table_unit}since{user_match.group(2)}"


def convert_time_values(
    values: np.ndarray, units: str, target_units: str, calendar: str
) -> np.ndarray:
    """Convert time values from *units* to *target_units* in *calendar*.

    The values are decoded to dates and encoded again, so the conversion is
    exact for the calendar. Raises ``ValueError`` when cftime cannot decode
    the units, such as ``months since`` in any calendar but ``360_day``.
    """

    try:
        dates = cftime.num2date(
            np.asarray(values, dtype="f8"),
            normalize_time_units(units),
            calendar=calendar,
        )
        converted = cftime.date2num(
            dates, normalize_time_units(target_units), calendar=calendar
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(str(exc)) from exc
    return np.asarray(converted, dtype="f8")


def normalize_time_units(units: str) -> str:
    match = re.match(
        r"^(\w+) since (\d{1,4})(?:-(\d{1,2})(?:-(\d{1,2}))?)?(.*)$",
        units,
    )
    if not match:
        return units
    unit, year, month, day, suffix = match.groups()
    return (
        f"{unit} since {int(year):04d}-{int(month or 1):02d}-"
        f"{int(day or 1):02d}{suffix or ''}"
    )


def add_time_delta(value: Any, delta: timedelta) -> Any:
    try:
        return value + delta
    except TypeError:
        return (
            datetime(
                value.year,
                value.month,
                value.day,
                int(value.hour),
                int(value.minute),
                int(value.second),
            )
            + delta
        )


def date_part(value: Any, precision: str) -> str:
    if precision == "minute":
        value = add_time_delta(value, timedelta(seconds=30))
    else:
        value = add_time_delta(value, timedelta(seconds=0.5))
    if precision == "year":
        return f"{value.year:04d}"
    if precision == "month":
        return f"{value.year:04d}{value.month:02d}"
    if precision == "day":
        return f"{value.year:04d}{value.month:02d}{value.day:02d}"
    if precision == "minute":
        return (
            f"{value.year:04d}{value.month:02d}{value.day:02d}"
            f"{value.hour:02d}{value.minute:02d}"
        )
    return (
        f"{value.year:04d}{value.month:02d}{value.day:02d}"
        f"{value.hour:02d}{value.minute:02d}{value.second:02d}"
    )


def find_time_axis(axes: Sequence[Axis]) -> tuple[int, Axis]:
    """Return the time axis index and axis from a sequence of axes."""

    for index, axis in enumerate(axes):
        names = {
            str(value).lower()
            for value in (
                axis.name,
                axis.out_name,
                axis.table_entry,
                axis.standard_name,
            )
            if value
        }
        if (
            str(axis.axis or "").upper() == "T"
            or "time" in names
            or any(name.startswith("time") for name in names)
        ):
            return index, axis
    raise ValueError(
        "No time axis was found. Pass an axis with axis='T' or time-like axis metadata."
    )


def metadata_time_axis(axis: Axis) -> Axis:
    values = axis.values_array()
    value = values.reshape(-1)[0] if values.size else 0.0
    value_item = value.item() if hasattr(value, "item") else value
    updates: dict[str, Any] = {"values": [value_item]}
    if axis.bounds is not None:
        bounds = bounds_as_pairs(
            axis.bounds_array(),
            len(values) if values.size else 1,
        )
        updates["bounds"] = bounds[:1].tolist()
    else:
        updates["bounds"] = [[float(value) - 0.5, float(value) + 0.5]]
    return axis.updated(**updates)


def bounds_as_pairs(bounds: np.ndarray, time_len: int) -> np.ndarray:
    if bounds.ndim == 1 and bounds.size == time_len + 1:
        return np.stack((bounds[:-1], bounds[1:]), axis=-1)
    if bounds.ndim == 1 and time_len == 1 and bounds.size == 2:
        return bounds.reshape(1, 2)
    if bounds.shape[:1] == (time_len,) and bounds.shape[-1] >= 2:
        return bounds
    raise ValueError(
        f"time_bounds shape {bounds.shape!r} does not match time_values length "
        f"{time_len}."
    )
