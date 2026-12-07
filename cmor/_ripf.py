"""The grammar of RIPF indices and variant labels.

A variant label such as ``r1i1p1f1`` is built from four indices:
realization, initialization, physics and forcing. Each index is a positive
integer, given either bare (``1``) or with its letter (``r1``). A prefixed
index may end in lowercase letters (``i202001a``) when the project's CV
allows it.

This module holds only the grammar. Whether a CV requires the letter or
allows a suffix is decided by
:class:`cmor._cv_models.VariantLabelComponent`. The module imports nothing
else from the package, so both the CV models and the dataset metadata can
use it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: The four RIPF index attributes, in label order.
RIPF_KEYS: tuple[str, ...] = (
    "realization_index",
    "initialization_index",
    "physics_index",
    "forcing_index",
)

#: The letter that precedes each index in a variant label.
RIPF_PREFIXES: dict[str, str] = {
    "realization_index": "r",
    "initialization_index": "i",
    "physics_index": "p",
    "forcing_index": "f",
}

#: Largest allowed index, as in CMOR3: the largest 32-bit signed integer.
RIPF_MAX: int = 2**31 - 1

# Index numbers use the ASCII digits only. Python's ``\d`` and ``int()``
# also accept digits such as "٣", which would then be written to the file.

#: The ``r<N>i<N>p<N>f<N>`` form that every variant label may take.
VARIANT_LABEL_RE = re.compile(r"r[0-9]+i[0-9]+p[0-9]+f[0-9]+")

# An index value that looks like a CV pattern rather than a value, such as a
# legacy POSIX pattern copied from the CV. Range checks skip it.
_PLACEHOLDER_RE = re.compile(r"[\\^$\[\]{,}]")

_BARE_RE = re.compile(r"[0-9]+")

# A bare number, or the index letter, a number and an optional suffix. The
# sign is allowed so that a negative number gets the range error rather
# than the format error.
_INDEX_RES: dict[str, re.Pattern[str]] = {
    key: re.compile(
        rf"(?P<bare>-?[0-9]+)|{prefix}(?P<number>-?[0-9]+)(?P<suffix>[a-z]*)"
    )
    for key, prefix in RIPF_PREFIXES.items()
}


# A label in RIPF form. Each number may be followed by lowercase letters; the
# lazy quantifiers keep a suffix from swallowing the next index letter.
_LABEL_RE = re.compile(
    r"r(?P<r>[0-9]+)(?P<rs>[a-z]*?)"
    r"i(?P<i>[0-9]+)(?P<is>[a-z]*?)"
    r"p(?P<p>[0-9]+)(?P<ps>[a-z]*?)"
    r"f(?P<f>[0-9]+)(?P<fs>[a-z]*)"
)


@dataclass(frozen=True)
class ParsedIndex:
    """An index value split into its parts."""

    #: The index letter, or ``None`` for a bare number.
    prefix: str | None
    number: int
    #: Lowercase letters after the number, or ``""``.
    suffix: str


def parse_index(key: str, value: Any) -> ParsedIndex | None:
    """Split *value* into its letter, number and suffix.

    Returns ``None`` if *value* isn't an index for *key*: a bare number, or
    the index letter followed by a number and optional lowercase letters.
    The number isn't range-checked.
    """

    match = _INDEX_RES[key].fullmatch(str(value))
    if match is None:
        return None
    if match["bare"] is not None:
        return ParsedIndex(prefix=None, number=int(match["bare"]), suffix="")
    return ParsedIndex(
        prefix=RIPF_PREFIXES[key], number=int(match["number"]), suffix=match["suffix"]
    )


def parse_label(label: Any) -> dict[str, ParsedIndex] | None:
    """Split a variant label into its four indices.

    Returns ``None`` if *label* isn't in the ``r<N>i<N>p<N>f<N>`` form, where
    each number may be followed by lowercase letters.
    """

    match = _LABEL_RE.fullmatch(str(label))
    if match is None:
        return None
    return {
        key: ParsedIndex(
            prefix=prefix, number=int(match[prefix]), suffix=match[f"{prefix}s"]
        )
        for key, prefix in RIPF_PREFIXES.items()
    }


def format_index(key: str, parsed: ParsedIndex, *, prefixed: bool) -> str:
    """Write *parsed* as an index value, with or without its letter.

    A value with a suffix always keeps its letter.
    """

    if prefixed or parsed.suffix:
        return f"{RIPF_PREFIXES[key]}{parsed.number}{parsed.suffix}"
    return str(parsed.number)


def is_bare_number(text: str) -> bool:
    """Whether *text* is an index given without its letter."""

    return _BARE_RE.fullmatch(text) is not None


def is_placeholder(text: str) -> bool:
    """Whether *text* looks like a CV pattern rather than an index value."""

    return _PLACEHOLDER_RE.search(text) is not None


def has_letter_suffix(key: str, text: str) -> bool:
    """Whether *text* is a prefixed index that ends in lowercase letters."""

    parsed = parse_index(key, text)
    return parsed is not None and parsed.prefix is not None and bool(parsed.suffix)


def index_range_error(key: str, value: Any) -> str | None:
    """Return an error if *value* isn't a positive integer index, else ``None``.

    The number must be written with the digits 0-9. The value may have its
    letter and, after it, a suffix of lowercase letters. Whether the CV
    allows the suffix is checked elsewhere.
    """

    parsed = parse_index(key, value)
    if parsed is None:
        prefix = RIPF_PREFIXES[key]
        return (
            f"{key}={value!r} must be a positive integer "
            f"(with optional '{prefix}' prefix, e.g. '{prefix}1')."
        )
    if not 1 <= parsed.number <= RIPF_MAX:
        return (
            f"{key}={value!r} numeric value {parsed.number} is out of the "
            f"valid range [1, {RIPF_MAX}]."
        )
    return None


def render_label(values: Mapping[str, Any]) -> str | None:
    """Build a variant label from the four indices in *values*.

    A bare number gets its letter, and any other value is kept as given, as
    CMOR3's ``cmor_addRIPF`` does. Returns ``None`` if an index is missing.
    """

    pieces: list[str] = []
    for key, prefix in RIPF_PREFIXES.items():
        value = values.get(key)
        if value in (None, ""):
            return None
        text = str(value)
        pieces.append(f"{prefix}{text}" if is_bare_number(text) else text)
    return "".join(pieces)
