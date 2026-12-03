"""The RIPF index grammar, and how project CVs apply it."""

from __future__ import annotations

from typing import Any

import pytest

from cmor import ControlledVocabulary, DatasetInfo, Variable
from cmor._ripf import (
    ParsedIndex,
    format_index,
    index_range_error,
    is_bare_number,
    parse_index,
    parse_label,
    render_label,
)
from cmor.exceptions import ControlledVocabularyError
from table_helpers import cmip7_project
from test_cmip6_datasets import (
    CMIP6_CV_FILE,
    CMIP6_TABLE_ROOT,
    _amip_attrs,
    _cmip6_project,
)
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


# ---------------------------------------------------------------------------
# variant_label and the indices
# ---------------------------------------------------------------------------


def test_parse_label():
    parsed = parse_label("r1i202001ap2f3")
    assert parsed is not None
    assert parsed["realization_index"] == ParsedIndex("r", 1, "")
    assert parsed["initialization_index"] == ParsedIndex("i", 202001, "a")
    assert parsed["physics_index"] == ParsedIndex("p", 2, "")
    assert parsed["forcing_index"] == ParsedIndex("f", 3, "")
    for label in ("r1i1p1", "x1i1p1f1", "r1i1p1f1 ", "r٣i1p1f1", "member-1"):
        assert parse_label(label) is None


def test_format_index():
    assert format_index("physics_index", ParsedIndex("p", 3, ""), prefixed=True) == "p3"
    assert format_index("physics_index", ParsedIndex("p", 3, ""), prefixed=False) == "3"
    assert (
        format_index("initialization_index", ParsedIndex("i", 2, "a"), prefixed=False)
        == "i2a"
    )


def test_cmip7_rejects_label_that_disagrees_with_indices(cmip7):
    with pytest.raises(
        ControlledVocabularyError,
        match="variant_label='r2i1p1f1' does not match realization_index='r1'",
    ):
        _cmip7_info(cmip7, realization_index="r1", variant_label="r2i1p1f1")


def test_cmip7_bare_index_agrees_with_label(cmip7):
    info = _cmip7_info(cmip7, realization_index=2, variant_label="r2i1p1f1")
    assert info.to_dict()["realization_index"] == "r2"


def test_cmip7_suffix_must_agree_with_label(cmip7):
    with pytest.raises(ControlledVocabularyError, match="does not match"):
        _cmip7_info(
            cmip7,
            initialization_index="i202001a",
            variant_label="r1i202001bp1f1",
        )


def test_cmip7_indices_derived_from_label(cmip7):
    base = {
        key: value for key, value in _CMIP7_BASE.items() if not key.endswith("_index")
    }
    info = cmip7.dataset_info({**base, "variant_label": "r3i202001ap2f4"})
    values = info.to_dict()
    assert values["realization_index"] == "r3"
    assert values["initialization_index"] == "i202001a"
    assert values["physics_index"] == "p2"
    assert values["forcing_index"] == "f4"


def test_cmip7_missing_indices_derived_from_label(cmip7):
    base = {k: v for k, v in _CMIP7_BASE.items() if k != "physics_index"}
    info = cmip7.dataset_info({**base, "variant_label": "r1i1p5f1"})
    assert info.to_dict()["physics_index"] == "p5"


def test_free_form_label_is_not_compared():
    cv = ControlledVocabulary({"variant_label": None})
    cv.validate_dataset_info(
        DatasetInfo(variant_label="member-7", realization_index=1),
        check_required=False,
    )


def test_indices_derived_only_when_required():
    cv = ControlledVocabulary({
        "required_global_attributes": ["variant_label", "physics_index"],
    })
    info = cv.get_dataset_info(DatasetInfo(variant_label="r1i2p3f4"))
    values = info.to_dict()
    assert values["physics_index"] == "p3"
    assert "realization_index" not in values


def test_cmip6_indices_derived_from_label_are_bare(tmp_path):
    if not (CMIP6_TABLE_ROOT / CMIP6_CV_FILE).exists():
        pytest.skip("cmip6-cmor-tables submodule not initialised")
    attrs = {
        key: value
        for key, value in _amip_attrs(tmp_path, variant_label="r3i1p2f4").items()
        if not key.endswith("_index")
    }
    values = _cmip6_project().dataset_info(attrs).to_dict()
    assert values["realization_index"] == "3"
    assert values["initialization_index"] == "1"
    assert values["physics_index"] == "2"
    assert values["forcing_index"] == "4"


def test_cmip6_rejects_label_that_disagrees_with_indices(tmp_path):
    if not (CMIP6_TABLE_ROOT / CMIP6_CV_FILE).exists():
        pytest.skip("cmip6-cmor-tables submodule not initialised")
    with pytest.raises(ControlledVocabularyError, match="does not match"):
        _cmip6_project().dataset_info(_amip_attrs(tmp_path, variant_label="r9i1p1f3"))


# ---------------------------------------------------------------------------
# Matching an index to the CV's form
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [("r3", "3"), ("3", "3"), (3, "3")],
)
def test_cmip6_index_loses_its_letter(tmp_path, value, expected):
    if not (CMIP6_TABLE_ROOT / CMIP6_CV_FILE).exists():
        pytest.skip("cmip6-cmor-tables submodule not initialised")
    info = _cmip6_project().dataset_info(_amip_attrs(tmp_path, realization_index=value))
    assert str(info.to_dict()["realization_index"]) == expected


def test_index_with_suffix_keeps_its_letter():
    cv = ControlledVocabulary({"initialization_index": ["^[0-9]+$"]})
    info = cv.get_dataset_info(DatasetInfo(initialization_index="i2a"))
    assert info.to_dict()["initialization_index"] == "i2a"


def test_index_kept_when_neither_form_is_accepted():
    cv = ControlledVocabulary({"physics_index": ["p1", "p2"]})
    info = cv.get_dataset_info(DatasetInfo(physics_index="3"))
    assert info.to_dict()["physics_index"] == "3"


# ---------------------------------------------------------------------------
# DatasetInfo.variant_label() without project tables
# ---------------------------------------------------------------------------


def test_variant_label_from_bare_indices_has_letters():
    info = DatasetInfo(
        realization_index=3, initialization_index=1, physics_index=1, forcing_index=1
    )
    assert info.variant_label() == "r3i1p1f1"


def test_variant_label_from_prefixed_indices():
    info = DatasetInfo(
        realization_index="r3",
        initialization_index="i202001a",
        physics_index=2,
        forcing_index="f1",
    )
    assert info.variant_label() == "r3i202001ap2f1"


def test_explicit_variant_label_is_returned_unchanged():
    assert DatasetInfo(variant_label="member-7").variant_label() == "member-7"


@pytest.mark.parametrize(
    "indices",
    [{}, {"realization_index": 1, "initialization_index": 1, "physics_index": 1}],
)
def test_no_variant_label_is_invented(indices):
    info = DatasetInfo(**indices)
    assert info.variant_label() == ""
    assert "variant_label" not in info.global_attributes(_tas())


def test_variant_label_built_without_project_tables():
    info = DatasetInfo(
        realization_index=3, initialization_index=1, physics_index=1, forcing_index=1
    )
    assert info.global_attributes(_tas())["variant_label"] == "r3i1p1f1"


def _tas() -> Variable:
    return Variable(name="tas", dimensions=("time",), units="K")


# ---------------------------------------------------------------------------
# One-item legacy patterns are checked
# ---------------------------------------------------------------------------


def _without_indices(values: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if not key.endswith("_index")}


def test_cmip7_requires_indices_without_label(cmip7):
    with pytest.raises(
        ControlledVocabularyError,
        match="missing: .*forcing_index.*physics_index.*realization_index",
    ):
        cmip7.cv.validate_dataset_info(
            cmip7.dataset_info(_without_indices(_CMIP7_BASE))
        )


def test_cmip7_label_supplies_required_indices(cmip7):
    info = cmip7.dataset_info({
        **_without_indices(_CMIP7_BASE),
        "variant_label": "r1i1p1f1",
    })
    attrs = info.global_attributes(cmip7.variable("tas_tavg-h2m-hxy-u"))
    assert attrs["realization_index"] == "r1"
    assert attrs["physics_index"] == "p1"
    assert attrs["forcing_index"] == "f1"


@pytest.mark.parametrize(
    "overrides",
    [
        {"realization_index": "1x"},
        {"physics_index": "q1"},
        {"forcing_index": "f1a"},
    ],
)
def test_cmip7_index_checked_against_pattern(cmip7, overrides):
    with pytest.raises(ControlledVocabularyError):
        _cmip7_info(cmip7, **overrides)


def test_cmip7_creation_date_checked_against_pattern(cmip7):
    with pytest.raises(ControlledVocabularyError, match="creation_date='garbage'"):
        cmip7.cv.validate_dataset_info(
            DatasetInfo.from_prepared({**_CMIP7_BASE, "creation_date": "garbage"}),
            check_required=False,
        )


# ---------------------------------------------------------------------------
# Letter suffixes
# ---------------------------------------------------------------------------


def test_suffix_decided_by_the_index_rule():
    cv = ControlledVocabulary({"initialization_index": {"i202001a": "January"}})
    cv.validate_dataset_info(
        DatasetInfo(initialization_index="i202001a"), check_required=False
    )
    with pytest.raises(ControlledVocabularyError, match="is not allowed"):
        cv.validate_dataset_info(
            DatasetInfo(initialization_index="i202001b"), check_required=False
        )


def test_suffix_rejected_without_an_index_rule():
    cv = ControlledVocabulary({"physics_index": ["p1"]})
    with pytest.raises(ControlledVocabularyError, match="letter suffix"):
        cv.validate_dataset_info(
            DatasetInfo(initialization_index="i202001a"), check_required=False
        )
