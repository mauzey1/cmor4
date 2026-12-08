"""Shared project-table schema foundations, document loading, and units.

Specialized schemas live with their readers in :mod:`cmor._coordinate_tables`
and :mod:`cmor._variable_tables`; only their shared behavior belongs here.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import cf_units
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .exceptions import TableValidationError


class TableModel(BaseModel):
    """Immutable, forward-compatible base for data read from project tables."""

    model_config = ConfigDict(
        frozen=True,
        extra="allow",
        coerce_numbers_to_str=True,
        populate_by_name=True,
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_empty_strings(cls, data: Any) -> Any:
        """Represent empty table values consistently as missing values."""

        if not isinstance(data, dict):
            return data
        return {
            key: None if isinstance(value, str) and value == "" else value
            for key, value in data.items()
        }


class TableHeader(TableModel):
    """Known table-header fields, with project extensions retained by Pydantic."""

    table_id: str | None = None
    Conventions: str | None = None
    data_specs_version: str | None = None
    table_date: str | None = None
    valid_min: Any = None
    valid_max: Any = None
    ok_min_mean_abs: Any = None
    ok_max_mean_abs: Any = None


class NamedTableEntry(TableModel):
    """Common identity and metadata fields shared by table row types."""

    name: str = Field(min_length=1)
    out_name: str | None = None
    units: str | None = None
    standard_name: str | None = None
    long_name: str | None = None
    type: str | None = None

    def validate_metadata(
        self,
        data: Mapping[str, Any],
        keys: Iterable[str],
        entity_type: str = "entry",
    ) -> None:
        """Reject runtime metadata that conflicts with this typed entry."""

        for key in keys:
            expected = getattr(self, key, None)
            user_value = data.get(key)
            if expected is None or user_value in (None, ""):
                continue
            if not metadata_value_matches(key, user_value, expected):
                raise TableValidationError(
                    f"{entity_type} {self.name!r} {key}={user_value!r} "
                    f"does not match table value {expected!r}."
                )

    def merge_metadata(
        self,
        data: dict[str, Any],
        keys: Iterable[str],
        entity_type: str = "entry",
    ) -> dict[str, Any]:
        """Fill in unset *keys* from this entry and reject conflicting values.

        A user value is kept when it matches the table value. Units that
        ``cf_units`` treats as equal but that are spelled differently, such as
        ``"W/m2"`` and ``"W m-2"``, are written in the table's spelling.
        """

        keys = tuple(keys)
        self.validate_metadata(data, keys, entity_type)
        for key in keys:
            expected = getattr(self, key, None)
            if expected is None:
                continue
            if data.get(key) in (None, "") or (
                key == "units" and "?" not in str(expected)
            ):
                data[key] = expected
        return data


def metadata_value_matches(key: str, value: Any, expected: Any) -> bool:
    """Return whether a user *value* for *key* agrees with the table value.

    A ``?`` in the table value matches any text, and ``"<unit> since ?"``
    matches any reference-time units. ``positive`` is compared without
    regard to case, and ``units`` that ``cf_units`` treats as equal match.
    """

    value_text = str(value)
    expected_text = str(expected)
    if expected_text.endswith(" since ?"):
        return " since " in value_text
    if "?" in expected_text:
        pattern = re.escape(expected_text).replace(r"\?", ".+")
        return re.fullmatch(pattern, value_text) is not None
    if key == "positive":
        return value_text.lower() == expected_text.lower()
    if key == "units":
        return value_text == expected_text or units_are_equal(value_text, expected_text)
    return value_text == expected_text


class DimensionedTableEntry(NamedTableEntry):
    """Table entry whose dimensions are stored in table (opposite) order."""

    dimensions: tuple[str, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _normalize_dimensions(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        value = data.get("dimensions")
        if isinstance(value, str):
            data["dimensions"] = tuple(value.split())
        elif value is None:
            data["dimensions"] = ()
        return data

    @property
    def runtime_dimensions(self) -> tuple[str, ...]:
        """Dimensions in the order used by CMOR runtime objects."""

        return tuple(reversed(self.dimensions))


class NamedDocument(TableModel):
    """Base that injects mapping keys as immutable entry names."""

    sections: ClassVar[tuple[str, ...]] = ()

    @model_validator(mode="before")
    @classmethod
    def _name_entries(cls, value: Any) -> Any:
        if isinstance(value, dict):
            value = dict(value)
            for section in cls.sections:
                cls._name_section(value, section)
        return value

    @staticmethod
    def _name_section(data: dict[str, Any], section: str) -> None:
        rows = data.get(section)
        if isinstance(rows, dict):
            data[section] = {
                str(name): (
                    {**row, "name": str(name)} if isinstance(row, dict) else row
                )
                for name, row in rows.items()
            }


def units_are_convertible(user_units: str, table_units: str) -> bool:
    """Return True if *user_units* and *table_units* are dimensionally
    compatible.

    Uses ``cf_units`` (a required dependency) for a proper udunits-based check,
    so that physically equivalent unit strings such as ``"degC"`` and ``"K"``
    or ``"hPa"`` and ``"Pa"`` are accepted even when the strings differ.

    If the unit strings cannot be parsed by ``cf_units`` (e.g. non-standard
    strings) the function falls back to requiring exact string equality.

    Parameters
    ----------
    user_units
        Units string supplied by the user.
    table_units
        Units string from the project table entry.

    Returns
    -------
    bool
        True when the units are the same string or are dimensionally
        convertible; False when they belong to different physical dimensions.

    Examples
    --------
    >>> units_are_convertible("degC", "K")
    True
    >>> units_are_convertible("hPa", "Pa")
    True
    >>> units_are_convertible("m s-1", "K")
    False
    >>> units_are_convertible("kg m-2 s-1", "kg m-2 s-1")
    True
    """
    if user_units == table_units:
        return True
    try:
        a = cf_units.Unit(user_units)
        b = cf_units.Unit(table_units)
        return a.is_convertible(b)
    except Exception:
        # Unit strings not parseable by cf_units: require exact equality.
        return False


def units_are_equal(user_units: str, table_units: str) -> bool:
    """Return True if ``cf_units`` treats the two unit strings as equal.

    Equal units differ only in spelling, such as ``"W/m2"`` and ``"W m-2"``
    or ``"kelvin"`` and ``"K"``. Values in one need no conversion to the
    other. Latitude and longitude units must also name the same direction,
    so ``"degrees_east"`` does not equal ``"degrees_north"``. Strings that
    ``cf_units`` cannot parse are equal only if they are the same string.
    """
    if user_units == table_units:
        return True
    if _compass_direction(user_units) != _compass_direction(table_units):
        # cf_units treats degrees_north, degrees_east and so on as one unit.
        return False
    try:
        return bool(cf_units.Unit(user_units) == cf_units.Unit(table_units))
    except Exception:
        return False


_COMPASS_RE = re.compile(r"degrees?_?(north|east|south|west|[NESW])$", re.IGNORECASE)


def _compass_direction(units: str) -> str | None:
    """Return the compass direction of a latitude or longitude unit, if any."""
    match = _COMPASS_RE.fullmatch(units.strip())
    if match is None:
        return None
    return match.group(1).upper()[0]
