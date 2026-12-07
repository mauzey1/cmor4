"""The RIPF index grammar, and how project CVs apply it."""

from __future__ import annotations

from typing import Any

import pytest

from cmor import DatasetInfo
from cmor._ripf import (
    ParsedIndex,
    index_range_error,
    is_bare_number,
    parse_index,
    render_label,
)
from cmor.exceptions import ControlledVocabularyError
from table_helpers import cmip7_project
from test_ripf_normalization import _CMIP7_BASE

# ---------------------------------------------------------------------------
# Grammar
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, parsed",
    [
        (3, ParsedIndex(prefix=None, number=3, suffix="")),
        ("3", ParsedIndex(prefix=None, number=3, suffix="")),
        ("p3", ParsedIndex(prefix="p", number=3, suffix="")),
        ("p0", ParsedIndex(prefix="p", number=0, suffix="")),
        ("-1", ParsedIndex(prefix=None, number=-1, suffix="")),
        ("p202001ab", ParsedIndex(prefix="p", number=202001, suffix="ab")),
    ],
)
def test_parse_index(value, parsed):
    assert parse_index("physics_index", value) == parsed


@pytest.mark.parametrize(
    "value", ["٣", "p٣", "1_0", " 2", "2 ", "+4", "p", "x1", "1.5", "3a", "r3"]
)
def test_parse_index_rejects(value):
    assert parse_index("physics_index", value) is None


@pytest.mark.parametrize("value", ["٣", "p٣", "1_0", " 2", "+4", "١٢"])
def test_index_must_use_ascii_digits(value):
    error = index_range_error("physics_index", value)
    assert error is not None
    assert "must be a positive integer" in error


@pytest.mark.parametrize("value", [0, "p0", -1, 2**31, f"p{2**31}"])
def test_index_out_of_range(value):
    error = index_range_error("physics_index", value)
    assert error is not None
    assert "out of the valid range" in error


@pytest.mark.parametrize("value", [1, "1", "p1", str(2**31 - 1), "p202001a"])
def test_index_in_range(value):
    assert index_range_error("physics_index", value) is None


def test_bare_number_is_ascii_only():
    assert is_bare_number("12")
    assert not is_bare_number("١٢")
    assert not is_bare_number("p1")


def test_render_label():
    values = {
        "realization_index": 3,
        "initialization_index": "i202001a",
        "physics_index": "1",
        "forcing_index": "f2",
    }
    assert render_label(values) == "r3i202001ap1f2"
    assert render_label({**values, "physics_index": None}) is None


# ---------------------------------------------------------------------------
# Project CVs
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cmip7():
    return cmip7_project("tables/CMIP7_atmos.json")


def _cmip7_info(project, **overrides: Any) -> DatasetInfo:
    return project.dataset_info({**_CMIP7_BASE, **overrides})


@pytest.mark.parametrize("value", ["p٣", "٣"])
def test_cmip7_rejects_non_ascii_index_digits(cmip7, value):
    with pytest.raises(ControlledVocabularyError, match="must be a positive integer"):
        _cmip7_info(cmip7, physics_index=value)


def test_dataset_info_rejects_non_ascii_index_digits():
    with pytest.raises(ValueError, match="must be a positive integer"):
        DatasetInfo(physics_index="p٣")
