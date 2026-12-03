"""Translation and matching of the regular expressions in CV lists."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from cmor._cv_models import AttributeRule
from cmor._cv_patterns import (
    matches_choice,
    matches_component,
    pattern_dialect,
    posix_to_python,
)
from table_helpers import (
    CMIP7_TABLE_ROOT,
    DRCDP_TABLE_ROOT,
    OBS4MIPS_TABLE_ROOT,
    PROJECT_TABLE_ROOT,
)
from test_cmip6_datasets import _amip_attrs

# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pattern, dialect",
    [
        (r"^r[[:digit:]]\{1,\}$", "bre"),
        (r"^CF-1.7 CMIP-6.[0-2]\( UGRID-1.0\)\{0,\}$", "bre"),
        (r"^a\(b\)$", "bre"),
        (r"^r[[:digit:]]+$", "bre"),
        (r"^Licensed .* (see https://x)\.$", "bre"),
        (r"^Scenario.*$", "bre"),
        (r"^(gn|gr)$", "python"),
        (r"^r\d+$", "python"),
        ("gn", "python"),
    ],
)
def test_pattern_dialect(pattern, dialect):
    assert pattern_dialect(pattern) == dialect


@pytest.mark.parametrize(
    "pattern, dialect, expected",
    [
        (r"a\{2,\}", "bre", "a{2,}"),
        (r"\(ab\)\{0,\}", "bre", "(ab){0,}"),
        ("(ab)", "bre", r"\(ab\)"),
        ("a|b+c?", "bre", r"a\|b\+c\?"),
        (r"a\.b", "bre", r"a\.b"),
        ("[[:digit:]][[:alpha:]][[:space:]]", "bre", r"[0-9][A-Za-z]\s"),
        ("(ab)+", "python", "(ab)+"),
        ("[[:digit:]]+", "python", "[0-9]+"),
    ],
)
def test_posix_to_python(pattern, dialect, expected):
    assert posix_to_python(pattern, dialect) == expected


def test_bre_groups_and_literal_parentheses():
    conventions = r"^CF-1.7 CMIP-6.[0-2]\( UGRID-1.0\)\{0,\}$"
    assert matches_choice("CF-1.7 CMIP-6.2", conventions)
    assert matches_choice("CF-1.7 CMIP-6.2 UGRID-1.0", conventions)
    assert not matches_choice("CF-1.7 CMIP-6.3", conventions)

    literal = r"^see (https://x) now\.\{0,1\}$"
    assert matches_choice("see (https://x) now", literal)
    assert not matches_choice("see https://x now", literal)


def test_digit_class_is_ascii_only():
    assert matches_choice("p3", r"^p[[:digit:]]\{1,\}$")
    assert not matches_choice("p٣", r"^p[[:digit:]]\{1,\}$")
    assert not matches_choice("p٣", r"^p[[:digit:]]+$")


def test_pattern_with_posix_marker_is_read_as_bre():
    # A POSIX class makes the whole item a BRE, so + ( ) | are literals.
    assert matches_choice("r1+", r"^r[[:digit:]]+$")
    assert not matches_choice("r11", r"^r[[:digit:]]+$")
    assert matches_choice("r1(x|y)", r"^r[[:digit:]](x|y)$")
    assert not matches_choice("r1x", r"^r[[:digit:]](x|y)$")

    # Parentheses in an anchored wildcard pattern are literal, as in the
    # CMIP6 license pattern.
    pattern = r"^Licensed .* (see https://x)\.$"
    assert matches_choice("Licensed A (see https://x).", pattern)
    assert not matches_choice("Licensed A see https://x.", pattern)
    assert not matches_choice("Licensed A (see https://y).", pattern)


def test_python_patterns_are_unchanged():
    assert matches_choice("gr", "^(gn|gr)$")
    assert not matches_choice("(gn|gr)", "^(gn|gr)$")
    assert matches_choice("ScenarioMIP", "^Scenario.*$")


def test_invalid_patterns_match_only_themselves():
    assert matches_choice("a[", "a[")
    assert not matches_choice("a", "a[")
    assert matches_component("a[", "a[")
    assert not matches_component("ab", "a[")


def test_component_match_searches():
    assert matches_component("AOGCM AER", "AER")
    assert matches_component("BAD", "A")
    assert not matches_component("AOGCM", "^AER$")


# ---------------------------------------------------------------------------
# Every pattern in the bundled CVs
# ---------------------------------------------------------------------------

_CV_FILES = {
    "CMIP6": PROJECT_TABLE_ROOT / "cmip6-cmor-tables" / "Tables" / "CMIP6_CV.json",
    "CMIP7": CMIP7_TABLE_ROOT / "tables-cvs" / "cmor-cvs.json",
    "obs4MIPs": OBS4MIPS_TABLE_ROOT / "Tables" / "obs4MIPs_CV.json",
    "DRCDP": DRCDP_TABLE_ROOT / "Tables" / "DRCDP_CV.json",
}

_REGEX_LIKE = re.compile(r"[\\^$\[\]{}()|*+?]")

_CMIP6_LICENSE = _amip_attrs(Path("."))["license"]

# (project, attribute): (values the CV accepts, values it rejects)
_CASES: dict[tuple[str, str], tuple[tuple[str, ...], tuple[str, ...]]] = {
    ("CMIP6", "Conventions"): (
        ("CF-1.7 CMIP-6.2", "CF-1.7 CMIP-6.0 UGRID-1.0"),
        ("CF-1.7 CMIP-6.3", "CF-1.7 CMIP-6.2( UGRID-1.0)", "CF-1.12"),
    ),
    ("CMIP6", "license"): (
        (_CMIP6_LICENSE,),
        (
            "CC-BY-4.0",
            _CMIP6_LICENSE.replace("Creative Commons", "proprietary"),
            _CMIP6_LICENSE.replace("(", "").replace(")", ""),
        ),
    ),
    ("CMIP6", "tracking_id"): (
        ("hdl:21.14100/02d7d4c5-3c7e-4f4b-9d1e-0f3a0b9c1d2e",),
        ("hdl:21.14107/02d7d4c5", "02d7d4c5"),
    ),
    ("CMIP6", "further_info_url"): (
        (
            "https://furtherinfo.es-doc.org/CMIP6.PCMDI.PCMDI-test-1-0.amip.none.r1i1p1f1",
        ),
        ("https://example.org/CMIP6",),
    ),
    ("CMIP6", "data_specs_version"): (("01.00.33",), ("1.0.33", "01.00", "٠1.00.33")),
    ("CMIP6", "variant_label"): (
        ("r1i1p1f1", "r10i2p3f40"),
        ("r1i1p1", "r1i202001ap1f1", "r٣i1p1f1", "1i1p1f1"),
    ),
    **{
        ("CMIP6", key): (("1", "12", "[3]"), ("r1", "٣", "1a", ""))
        for key in (
            "realization_index",
            "initialization_index",
            "physics_index",
            "forcing_index",
        )
    },
    ("CMIP7", "creation_date"): (
        ("2026-12-03T10:00:00Z",),
        ("garbage", "2026-12-03 10:00:00", "2026-12-03T10:00:00"),
    ),
    ("CMIP7", "tracking_id"): (
        ("hdl:21.14107/1c4f33bb-12a4-46cd-b22f-3d78ada73c58",),
        ("hdl:21.14107/xyz", "1c4f33bb-12a4-46cd-b22f-3d78ada73c58"),
    ),
    ("CMIP7", "realization_index"): (("r1", "r12"), ("1", "r1a", "r٣")),
    ("CMIP7", "physics_index"): (("p1", "p12"), ("1", "p1a", "p٣")),
    ("CMIP7", "forcing_index"): (("f1", "f12"), ("1", "f1a", "f٣")),
    ("CMIP7", "initialization_index"): (
        ("i1", "i202001", "i202001a", "i202001abc"),
        ("1", "i1a", "i202001f", "i2020٠1"),
    ),
    ("CMIP7", "variant_label"): (
        ("r1i1p1f1", "r1i202001ap1f1"),
        ("r1i1p1", "r1i1ap1f1", "r1i1p٣f1"),
    ),
}

# Entries whose patterns aren't anchored at the start, so a search also
# matches inside a longer value. Attribute values use a full match.
_UNANCHORED = {
    ("CMIP6", "tracking_id"),
    ("CMIP6", "further_info_url"),
    ("CMIP6", "variant_label"),
}


def _load_cv(project: str) -> dict[str, Any]:
    path = _CV_FILES[project]
    if not path.exists():
        pytest.skip(f"{path.relative_to(PROJECT_TABLE_ROOT)} is not available")
    with path.open() as handle:
        return json.load(handle)["CV"]


def _regex_like_entries(cv: dict[str, Any]) -> set[str]:
    return {
        name
        for name, definition in cv.items()
        if isinstance(definition, list)
        and any(
            isinstance(item, str) and _REGEX_LIKE.search(item) for item in definition
        )
    }


@pytest.mark.parametrize("project", sorted(_CV_FILES))
def test_every_cv_pattern_has_cases(project):
    entries = _regex_like_entries(_load_cv(project))
    covered = {name for name_project, name in _CASES if name_project == project}
    assert entries == covered


@pytest.mark.parametrize("project, name", sorted(_CASES))
def test_cv_pattern_accepts_and_rejects(project, name):
    rule = AttributeRule.from_definition(name, _load_cv(project)[name])
    good, bad = _CASES[project, name]
    for value in good:
        assert rule.accepts(value, {}), value
    for value in bad:
        assert not rule.accepts(value, {}), value


@pytest.mark.parametrize("project", ["CMIP6", "CMIP7"])
def test_full_match_and_search_differ_only_for_unanchored_patterns(project):
    cv = _load_cv(project)
    differ = set()
    for name in _regex_like_entries(cv):
        good, _ = _CASES[project, name]
        for item in cv[name]:
            for value in good:
                if not matches_choice(value, item):
                    continue
                longer = f"x{value}"
                if matches_component(longer, item) != matches_choice(longer, item):
                    differ.add((project, name))
    assert differ == {key for key in _UNANCHORED if key[0] == project}
