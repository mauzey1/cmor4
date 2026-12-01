from __future__ import annotations

import json

import numpy as np
from netCDF4 import Dataset
import pytest
import xarray as xr

import cmor
from pydantic import ValidationError

from cmor import Axis, DatasetInfo, Grid, Variable, ZFactor
from cmor._metadata import DatasetMetadata
from cmor._netcdf import apply_dataset_encoding
from cmor._coordinate_tables import (
    CoordinateTableDocument,
    FormulaTableDocument,
    GridTableDocument,
)

from cmor._variable_tables import VariableTableDocument
from dataset_helpers import dataset_info, horizontal_axes, time_axis
from table_helpers import cmip7_project


def test_coordinate_document_normalizes_runtime_values_and_dimensions() -> None:
    document = CoordinateTableDocument.model_validate({
        "axis_entry": {
            "levels": {
                "dimensions": "x y",
                "requested": ["1", "2.5"],
                "requested_bounds": "0 1.5 1.5 3",
            }
        }
    })

    entry = document.axis_entry["levels"]
    assert entry.name == "levels"
    assert entry.runtime_dimensions == ("y", "x")
    assert entry.runtime_values == [1, 2.5]
    assert entry.runtime_bounds == [[0, 1.5], [1.5, 3]]


def test_table_documents_normalize_empty_strings_to_none() -> None:
    document = VariableTableDocument.model_validate({
        "Header": {"table_id": "Amon", "valid_min": ""},
        "variable_entry": {
            "tas": {
                "out_name": "",
                "units": "K",
                "valid_min": "",
            }
        },
    })

    entry = document.variable_entry["tas"]
    assert document.header is not None
    assert document.header.valid_min is None
    assert entry.out_name is None
    assert entry.valid_min is None
    assert entry.units == "K"


def test_all_table_documents_reject_non_mapping_rows() -> None:
    documents_and_sections = (
        (CoordinateTableDocument, "axis_entry"),
        (FormulaTableDocument, "formula_entry"),
        (GridTableDocument, "mapping_entry"),
        (VariableTableDocument, "variable_entry"),
    )

    for document, section in documents_and_sections:
        with pytest.raises(ValidationError):
            document.model_validate({section: {"bad": ["not", "a", "row"]}})


def test_variable_document_attaches_source_provenance(tmp_path) -> None:
    path = tmp_path / "variables.json"
    path.write_text(
        json.dumps({
            "Header": {"table_id": "Table Amon"},
            "variable_entry": {
                "tas": {"out_name": "tas", "dimensions": "lon lat time", "units": "K"}
            },
        })
    )

    document = VariableTableDocument.model_validate_json(path.read_text())
    entry = document.resolved_entries(path)["tas"]

    assert entry.table_id == "Amon"
    assert entry.table_file == path
    assert entry.runtime_dimensions == ("time", "lat", "lon")


@pytest.mark.parametrize(
    ("model", "values"),
    (
        (Axis, {"name": "x"}),
        (Variable, {"name": "tas"}),
        (ZFactor, {"name": "p0"}),
        (Grid, {}),
    ),
)
def test_runtime_components_reject_unknown_constructor_fields(model, values) -> None:
    with pytest.raises(ValidationError, match="unexpected_field"):
        model.model_validate({**values, "unexpected_field": 1})


@pytest.mark.parametrize(
    "model, values", ((Axis, {"name": "x"}), (Variable, {"name": "tas"}))
)
@pytest.mark.parametrize(
    "given, expected", (("up", "up"), ("Up", "up"), ("DOWN", "down"), (None, None))
)
def test_positive_accepts_any_case(model, values, given, expected) -> None:
    assert model(**values, positive=given).positive == expected


@pytest.mark.parametrize(
    "model, values", ((Axis, {"name": "x"}), (Variable, {"name": "tas"}))
)
@pytest.mark.parametrize("given", ("sideways", ""))
def test_positive_rejects_other_values(model, values, given) -> None:
    with pytest.raises(ValidationError, match="positive"):
        model(**values, positive=given)


def test_project_axis_positive_accepts_any_case() -> None:
    project = cmip7_project("tables/CMIP7_atmos.json")

    assert project.axis("plev19", positive="Down").positive == "down"


def test_canonical_encoding_names_produce_netcdf_output() -> None:
    variable = Variable(
        name="tas", variable_id="tas", missing_value=0.0, chunksizes=(2,)
    )
    dataset = xr.Dataset({"tas": (("x",), np.array([0.0, 1.0]))})
    apply_dataset_encoding(dataset, DatasetMetadata(), variable, None)

    assert dataset["tas"].attrs["missing_value"] == 0.0
    assert dataset["tas"].encoding["_FillValue"] == 0.0
    assert dataset["tas"].encoding["chunksizes"] == (2,)
    assert (
        Grid(grid_mapping_name="latitude_longitude").mapping_attributes()[
            "grid_mapping_name"
        ]
        == "latitude_longitude"
    )


def test_dataset_info_has_an_explicit_serialization_boundary() -> None:
    info = DatasetInfo.from_prepared({
        "activity_id": "CMIP",
        "custom_attribute": "value",
    })

    assert info.activity_id == "CMIP"
    assert info.to_dict()["custom_attribute"] == "value"
    assert not hasattr(info, "get")
    with pytest.raises(TypeError):
        _ = info["activity_id"]  # type: ignore[index]


def test_common_dataset_controls_are_declared_typed_fields() -> None:
    info = DatasetInfo.from_prepared({
        "variant_label": "r2i1p1f1",
        "create_subdirectories": "false",
        "output_file_template": "<variable_id>",
        "region": "glb",
    })

    assert info.variant_label_value == "r2i1p1f1"
    assert info.variant_label() == "r2i1p1f1"
    assert info.create_subdirectories is False
    assert info.output_file_template == "<variable_id>"
    assert info.region == "glb"
    assert "variant_label" not in info.extra
    assert info.to_dict()["variant_label"] == "r2i1p1f1"


@pytest.mark.parametrize(
    ("encoding", "dtype"),
    [(None, np.float32), ({"tas": {"dtype": "f8"}}, np.float64)],
)
def test_missing_value_has_variable_type(tmp_path, encoding, dtype) -> None:
    project = cmip7_project()
    info = project.dataset_info(dataset_info(tmp_path))
    variable = project.variable(
        "tas_tavg-h2m-hxy-u", table_id="atmos", missing_value=np.float32(1.0e20)
    )

    path = cmor.cmorize(
        info,
        variable,
        [
            time_axis(project, values=[15.0], bounds=[[0.0, 30.0]]),
            *horizontal_axes(project),
        ],
        np.ones((1, 2, 2), dtype="f4"),
        path=tmp_path / "tas.nc",
        encoding=encoding,
    )

    with Dataset(path) as output:
        tas = output.variables["tas"]
        assert tas.dtype == dtype
        assert np.asarray(tas.getncattr("_FillValue")).dtype == dtype
        assert np.asarray(tas.getncattr("missing_value")).dtype == dtype
