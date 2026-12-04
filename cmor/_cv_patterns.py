"""Translate and match the regular expressions in CV lists.

A CV list item is tried first as a literal value and then as a regular
expression. Older CVs, such as CMIP6's, write some of these as POSIX basic
regular expressions (BRE). In a BRE, ``\\(``, ``\\)``, ``\\{`` and ``\\}``
are operators and a bare ``(`` is a literal character. Python's :mod:`re`
reads them the other way round, so each item is translated before it is
matched.

An item is read as a BRE when it has any POSIX marker: a BRE escape, a POSIX
character class, or the ``^….*`` form of the CMIP6 ``license`` pattern, whose
parentheses are literal. This is how CMOR3 reads every CV list item. Other
items are read as Python regular expressions, so new CVs can use Python
syntax.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Literal

Dialect = Literal["bre", "python"]

# POSIX character classes and their Python equivalents. Digits are ASCII only,
# as in the C locale: Python's ``\d`` also matches digits such as "٣".
POSIX_CLASSES: dict[str, str] = {
    "[[:digit:]]": "[0-9]",
    "[[:space:]]": r"\s",
    "[[:alpha:]]": "[A-Za-z]",
}

# Characters that are operators after a backslash in a BRE, and literals
# without one. ``\|``, ``\+`` and ``\?`` are GNU extensions.
_BRE_OPERATORS = frozenset("(){}|+?")

_TOKEN_RE = re.compile(
    "|".join(re.escape(name) for name in POSIX_CLASSES) + r"|\\.|.", re.DOTALL
)

# An item that starts with ``^`` and contains ``.*``, the form of the CMIP6
# ``license`` pattern.
_ANCHORED_WILDCARD_RE = re.compile(r"^\^.*\.\*")

# Characters that make a one-item CV value look like a pattern rather than a
# value, so it is not used as a default.
REGEX_META_RE = re.compile(r"[\\^$\[\]{,}()|]")


# BRE escapes that Python reads differently.
_BRE_ESCAPES = ("\\{", "\\}", "\\(", "\\)")


def pattern_dialect(pattern: str) -> Dialect:
    """Return how *pattern* is read.

    As a BRE if it contains ``\\{``, ``\\}``, ``\\(``, ``\\)`` or a POSIX
    class, or starts with ``^`` and contains ``.*``. Otherwise as a Python
    regular expression.
    """

    if (
        any(escape in pattern for escape in _BRE_ESCAPES)
        or any(name in pattern for name in POSIX_CLASSES)
        or _ANCHORED_WILDCARD_RE.match(pattern)
    ):
        return "bre"
    return "python"


def posix_to_python(pattern: str, dialect: Dialect) -> str:
    """Translate *pattern*, read as *dialect*, into Python syntax.

    Both dialects translate the POSIX classes in :data:`POSIX_CLASSES`. A BRE
    also swaps escaped and bare ``( ) { } | + ?``: ``\\(`` becomes a group
    and ``(`` a literal parenthesis.
    """

    bre = dialect == "bre"
    return "".join(_translate_token(token, bre) for token in _TOKEN_RE.findall(pattern))


def _translate_token(token: str, bre: bool) -> str:
    if token in POSIX_CLASSES:
        return POSIX_CLASSES[token]
    if not bre:
        return token
    if len(token) == 2 and token[1] in _BRE_OPERATORS:
        return token[1]
    if token in _BRE_OPERATORS:
        return "\\" + token
    return token


@lru_cache(maxsize=1024)
def _compiled(pattern: str) -> re.Pattern[str] | None:
    try:
        return re.compile(posix_to_python(pattern, pattern_dialect(pattern)))
    except re.error:
        return None


def matches_choice(value: str, choice: str) -> bool:
    """Whether *value* is the CV list item *choice*, or fully matches it.

    Used for attribute values, which must match the whole pattern. An item
    that isn't a valid pattern matches only itself.
    """

    if value == choice:
        return True
    compiled = _compiled(choice)
    return compiled is not None and compiled.fullmatch(value) is not None


def matches_component(value: str, pattern: Any) -> bool:
    """Whether *pattern* matches anywhere in *value*.

    Used for an experiment's ``source_type`` requirements, which CMOR checks
    with a search, so an unanchored pattern can match part of a value. A
    pattern that isn't valid matches only itself.
    """

    text = str(pattern)
    compiled = _compiled(text)
    if compiled is None:
        return value == text
    return compiled.search(value) is not None


def looks_like_posix_regex_list(value: Any) -> bool:
    """Whether *value* is a one-item list holding a legacy POSIX pattern."""

    if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], str):
        return False
    item = value[0]
    return any(
        indicator in item
        for indicator in ("\\{", "[[:digit:]]", "[[:space:]]", "[[:alpha:]]")
    ) or bool(_ANCHORED_WILDCARD_RE.match(item))
