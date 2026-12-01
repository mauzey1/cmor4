"""CMOR sets ``tracking_id`` and ``creation_date`` for each file it writes.

A prepared ``DatasetInfo`` never contains them, and a value supplied by the
user is dropped with a warning. ``tests/test_tracking_id_overwrite.py`` covers
the ``tracking_id`` cases.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import warnings

import numpy as np
import pytest
import xarray as xr

import cmor
from cmor._metadata import CMOR_OWNED_ATTRIBUTES
from dataset_helpers import dataset_info, horizontal_axes, time_axis
from table_helpers import cmip7_project

_DATE_IGNORED = "creation_date supplied in .* is ignored"
_USER_DATE = "1900-01-01T00:00:00Z"
TOS = "tos_tavg-u-hxy-sea"


@pytest.fixture(scope="module")
def project() -> cmor.ProjectTables:
    return cmip7_project()


def _cmorize(project, info, path: Path, **kwargs) -> dict:
    out = cmor.cmorize(
        info,
        project.variable(TOS, table_id="ocean"),
        [time_axis(project, values=[15.0], bounds=[[0.0, 30.0]])]
        + horizontal_axes(project),
        np.ones((1, 2, 2), dtype="f4"),
        path=path,
        **kwargs,
    )
    with xr.open_dataset(out) as ds:
        return dict(ds.attrs)


def test_dataset_info_has_no_cmor_owned_attributes(project, tmp_path):
    info = project.dataset_info(dataset_info(tmp_path))
    for key in CMOR_OWNED_ATTRIBUTES:
        assert key not in info.to_dict()


def test_required_check_does_not_need_cmor_owned_attributes(project, tmp_path):
    # Both are required by the CMIP7 CV, but CMOR writes them itself.
    assert set(CMOR_OWNED_ATTRIBUTES) <= set(project.cv.required_attributes)
    info = project.dataset_info({**dataset_info(tmp_path), "frequency": "mon"})
    prepared, _ = project._dataset_for_variable(
        info, project.variable(TOS, table_id="ocean")
    )
    assert not set(CMOR_OWNED_ATTRIBUTES) & set(prepared.to_dict())
    project.cv.validate_dataset_info(prepared)


def test_each_file_gets_its_own_creation_date(project, tmp_path, monkeypatch):
    info = project.dataset_info(dataset_info(tmp_path))
    times = iter([
        datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
        datetime(2026, 1, 2, 3, 4, 9, tzinfo=timezone.utc),
    ])

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return next(times)

    monkeypatch.setattr("cmor._metadata.datetime", _Clock)
    first = _cmorize(project, info, tmp_path / "a.nc")
    second = _cmorize(project, info, tmp_path / "b.nc")

    assert first["creation_date"] == "2026-01-02T03:04:05Z"
    assert second["creation_date"] == "2026-01-02T03:04:09Z"
    for attrs in (first, second):
        assert attrs["history"].startswith(f"{attrs['creation_date']} ; ")


def test_dataset_info_creation_date_dropped(project, tmp_path):
    with pytest.warns(UserWarning, match=_DATE_IGNORED):
        info = project.dataset_info({
            **dataset_info(tmp_path),
            "creation_date": _USER_DATE,
        })
    assert "creation_date" not in info.to_dict()
    assert _cmorize(project, info, tmp_path / "a.nc")["creation_date"] != _USER_DATE


def test_attrs_creation_date_dropped(project, tmp_path):
    info = project.dataset_info(dataset_info(tmp_path))
    with pytest.warns(UserWarning, match=_DATE_IGNORED):
        attrs = _cmorize(
            project, info, tmp_path / "a.nc", attrs={"creation_date": _USER_DATE}
        )
    assert attrs["creation_date"] != _USER_DATE


def test_no_project_creation_date_dropped(tmp_path):
    time = cmor.Axis(
        name="time",
        standard_name="time",
        axis="T",
        values=[0.0, 6.0],
        units="hours since 2020-01-01",
        calendar="standard",
        frequency="6hr",
    )
    variable = cmor.Variable(name="tas", dimensions=("time",), units="K")
    with pytest.warns(UserWarning, match=_DATE_IGNORED):
        out = cmor.cmorize(
            cmor.DatasetInfo(creation_date=_USER_DATE),
            variable,
            [time],
            np.full(2, 280.0),
            path=tmp_path / "np.nc",
        )
    with xr.open_dataset(out) as ds:
        assert ds.attrs["creation_date"] != _USER_DATE
        assert ds.attrs["history"].startswith(f"{ds.attrs['creation_date']} ; ")
        assert "tracking_id" not in ds.attrs


def test_dataset_info_round_trip_does_not_warn(project, tmp_path):
    # A prepared DatasetInfo holds no CMOR-owned values, so passing it back,
    # or its to_dict(), gives no "supplied ... is ignored" warning.
    prepared = project.dataset_info(dataset_info(tmp_path))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again = project.dataset_info(prepared)
        again_from_dict = project.dataset_info(prepared.to_dict())
    for info in (again, again_from_dict):
        for key in CMOR_OWNED_ATTRIBUTES:
            assert key not in info.to_dict()


def test_attrs_internal_keys_not_written(project, tmp_path):
    # Output controls and "_" keys are never global attributes, even in attrs.
    info = project.dataset_info(dataset_info(tmp_path))
    attrs = _cmorize(
        project,
        info,
        tmp_path / "a.nc",
        attrs={
            "tracking_prefix": "hdl:21.14107",
            "outpath": "elsewhere",
            "_private": "x",
            "comment": "kept",
        },
    )
    for key in ("tracking_prefix", "outpath", "_private"):
        assert key not in attrs
    assert attrs["comment"] == "kept"
