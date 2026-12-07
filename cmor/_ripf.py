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

#: The ``r<N>i<N>p<N>f<N>`` form that every variant label may take.
VARIANT_LABEL_RE = re.compile(r"r\d+i\d+p\d+f\d+")

# An index value that looks like a CV pattern rather than a value, such as a
# legacy POSIX pattern copied from the CV. Range checks skip it.
_PLACEHOLDER_RE = re.compile(r"[\\^$\[\]{,}]")

_BARE_RE = re.compile(r"\d+")

_SUFFIX_LETTERS = "abcdefghijklmnopqrstuvwxyz"


def is_bare_number(text: str) -> bool:
    """Whether *text* is an index given without its letter."""

    return _BARE_RE.fullmatch(text) is not None


def is_placeholder(text: str) -> bool:
    """Whether *text* looks like a CV pattern rather than an index value."""

    return _PLACEHOLDER_RE.search(text) is not None


def has_letter_suffix(key: str, text: str) -> bool:
    """Whether *text* is a prefixed index that ends in lowercase letters."""

    return re.fullmatch(rf"{RIPF_PREFIXES[key]}\d+[a-z]+", text) is not None


def index_range_error(key: str, value: Any) -> str | None:
    """Return an error if *value* isn't a positive integer index, else ``None``.

    The value may have its letter and, after it, a suffix of lowercase
    letters. Whether the CV allows the suffix is checked elsewhere.
    """

    prefix = RIPF_PREFIXES[key]
    text = str(value)
    has_prefix = text.startswith(prefix) and len(text) > 1
    numeric = text[1:].rstrip(_SUFFIX_LETTERS) if has_prefix else text
    try:
        number = int(numeric)
    except (TypeError, ValueError):
        return (
            f"{key}={value!r} must be a positive integer "
            f"(with optional '{prefix}' prefix, e.g. '{prefix}1')."
        )
    if not 1 <= number <= RIPF_MAX:
        return (
            f"{key}={value!r} numeric value {number} is out of the "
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
