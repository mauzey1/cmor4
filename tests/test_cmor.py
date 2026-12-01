from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
from netCDF4 import Dataset
import xarray as xr

import cmor
import cmor.exceptions
import cmor._time as time_utils
import cmor.axis as axis_validation
from cmor._paths import build_output_path
from cmor.tables import _build_table_info as build_table_info
from dataset_helpers import dataset_info, open_created_dataset
from table_helpers import cmip7_project


def horizontal_axes(project=None):
    if project is not None:
        return [
            project.axis(
                "latitude",
                values=[-45.0, 45.0],
                bounds=[[-90.0, 0.0], [0.0, 90.0]],
            ),
            project.axis(
                "longitude",
                values=[90.0, 270.0],
                bounds=[[0.0, 180.0], [180.0, 360.0]],
            ),
        ]
    return [
        cmor.Axis(
            name="latitude",
            values=[-45.0, 45.0],
            bounds=[[-90.0, 0.0], [0.0, 90.0]],
            units="degrees_north",
            standard_name="latitude",
            axis="Y",
        ),
        cmor.Axis(
            name="longitude",
            values=[90.0, 270.0],
            bounds=[[0.0, 180.0], [180.0, 360.0]],
            units="degrees_east",
            standard_name="longitude",
            axis="X",
        ),
    ]


def time_axis(project=None):
    if project is not None:
        return project.axis(
            "time",
            calendar="standard",
            frequency="mon",
            values=[15.0, 45.0],
            bounds=[[0.0, 30.0], [30.0, 60.0]],
            units="days since 2000-01-01",
        )
    return cmor.Axis(
        name="time",
        calendar="standard",
        frequency="mon",
        values=[15.0, 45.0],
        bounds=[[0.0, 30.0], [30.0, 60.0]],
        units="days since 2000-01-01",
        standard_name="time",
        axis="T",
    )


class Cmor4Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.project = cmip7_project()

    def test_metadata_classes_own_table_preparation_behavior(self):
        variable = cmor.Variable(
            name="sample",
            dimensions=["time"],
            attrs={"units": "1"},
            extra={"custom_key": "custom_value"},
        )
        axis = cmor.Axis(
            name="time", calendar="standard", frequency="mon", values=np.arange(2)
        )
        zfactor = cmor.ZFactor(name="p0", values=100000.0)

        updated = variable.updated(dimensions=["time", "lat", "lon"])
        self.assertEqual(updated.name, "sample")
        self.assertEqual(updated.dimensions, ["time", "lat", "lon"])
        self.assertEqual(updated.extra["custom_key"], "custom_value")
        self.assertEqual(axis.name, "time")
        self.assertEqual(zfactor.values, 100000.0)
        variable_id, labels = cmor.Variable(name="tas_tavg-h2m-hxy-u").names()
        self.assertEqual(variable_id, "tas")
        self.assertEqual(labels["branded_name"], "tas_tavg-h2m-hxy-u")
        self.assertEqual(labels["vertical_label"], "h2m")

        with tempfile.TemporaryDirectory() as tmp_dir:
            prepared_info = self.project.dataset_info(dataset_info(Path(tmp_dir)))
            prepared_variable = self.project.variable(
                "tos_tavg-u-hxy-sea", table_id="ocean"
            )
        prepared_axis = self.project.axis(
            "time", calendar="standard", frequency="mon", values=np.arange(2)
        )
        prepared_zfactor = self.project.zfactor("p0", values=100000.0)

        self.assertIsInstance(prepared_info, cmor.DatasetInfo)
        self.assertIsInstance(prepared_variable, cmor.Variable)
        self.assertIsInstance(prepared_axis, cmor.Axis)
        self.assertIsInstance(prepared_zfactor, cmor.ZFactor)

    def test_dataset_info_prepares_project_global_attributes(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            variable = self.project.variable("tos_tavg-u-hxy-sea", table_id="ocean")
            info = self.project.dataset_info(dataset_info(Path(tmp_dir)))

        attrs = info.global_attributes(variable)

        self.assertEqual(info.source_id, "CNRM-ESM2-1e")
        self.assertEqual(info.variant_label(), "r9i1p1f3")
        self.assertEqual(attrs["variable_id"], "tos")
        self.assertEqual(attrs["branded_variable"], "tos_tavg-u-hxy-sea")
        self.assertNotIn("frequency", attrs)
        self.assertIn("license", attrs)
        self.assertIn("tracking_id", attrs)

    def test_project_builds_table_backed_metadata_classes(self):
        variable = self.project.variable(
            "tos_tavg-u-hxy-sea",
            table_id="ocean",
        )
        axis = self.project.axis(
            "latitude",
            values=[-45.0, 45.0],
        )
        with self.assertWarnsRegex(RuntimeWarning, "false_easting"):
            grid = self.project.grid("sample_user_mapping")
        zfactor = self.project.zfactor(
            "p0",
            values=100000.0,
        )

        self.assertEqual(variable.variable_id, "tos")
        self.assertEqual(variable.units, "degC")
        self.assertEqual(variable.dimensions, ("time", "latitude", "longitude"))
        self.assertEqual(axis.out_name, "lat")
        self.assertEqual(axis.units, "degrees_north")
        self.assertEqual(axis.axis, "Y")
        self.assertNotIn("type", axis.extra)
        self.assertEqual(grid.coordinates, ["rlon", "rlat"])
        self.assertIn("false_easting", grid.params)
        self.assertEqual(zfactor.units, "Pa")
        self.assertEqual(
            zfactor.standard_name,
            "reference_air_pressure_for_atmosphere_vertical_coordinate",
        )

    def test_writes_basic_ocean_surface_temperature(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            variable = self.project.variable(
                "tos_tavg-u-hxy-sea",
                table_id="ocean",
                missing_value=np.float32(1.0e20),
            )
            info = self.project.dataset_info(dataset_info(Path(tmp_dir)))
            axes = [time_axis(self.project), *horizontal_axes(self.project)]
            data = np.arange(8, dtype="f4").reshape(2, 2, 2)

            path = cmor.cmorize(info, variable, axes, data)

            self.assertEqual(
                path.name,
                "tos_tavg-u-hxy-sea_mon_glb_g101_CNRM-ESM2-1e_amip_"
                "r9i1p1f3_200001-200002.nc",
            )
            self.assertIn(
                "CMIP7/CMIP/CNRM-CERFACS/CNRM-ESM2-1e/amip/r9i1p1f3/glb/mon/"
                "tos/tavg-u-hxy-sea/g101/v20200101",
                str(path),
            )

            with xr.open_dataset(path, decode_times=False) as opened:
                ds = opened.load()

            self.assertEqual(ds["tos"].dims, ("time", "lat", "lon"))
            self.assertEqual(ds["tos"].attrs["units"], "degC")
            self.assertEqual(
                ds["tos"].attrs["branded_variable_name"], "tos_tavg-u-hxy-sea"
            )
            self.assertEqual(ds["lat"].attrs["bounds"], "lat_bnds")
            self.assertEqual(ds.attrs["variant_label"], "r9i1p1f3")

    def test_axis_validation_matches_cmor_time_and_bounds_checks(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            variable = self.project.variable(
                "tos_tavg-u-hxy-sea",
                table_id="ocean",
            )
            info = self.project.dataset_info(dataset_info(Path(tmp_dir)))
            with warnings.catch_warnings(record=True) as early_warnings:
                warnings.simplefilter("always")
                axes = [
                    self.project.axis(
                        "time",
                        calendar="standard",
                        frequency="mon",
                        values=[15.0, 45.0],
                        bounds=[[0.0, 31.0], [31.0, 60.0]],
                        units="days since 2000-01-01",
                    ),
                    *horizontal_axes(self.project),
                ]
            early_messages = [str(item.message) for item in early_warnings]
            self.assertFalse(
                any("bound midpoints" in message for message in early_messages)
            )

            with self.assertWarnsRegex(RuntimeWarning, "bound midpoints"):
                ds = open_created_dataset(
                    info,
                    variable,
                    axes,
                    np.ones((2, 2, 2), dtype="f4"),
                )

            np.testing.assert_allclose(ds["time"].values, [15.5, 45.5])

            bad_interval_axes = [
                self.project.axis(
                    "time",
                    calendar="standard",
                    frequency="mon",
                    values=[15.0, 45.0, 90.0],
                    bounds=[[0.0, 30.0], [30.0, 60.0], [60.0, 120.0]],
                    units="days since 2000-01-01",
                ),
                *horizontal_axes(self.project),
            ]
            with self.assertRaisesRegex(
                cmor.AxisValidationError,
                "Time interval mismatch detected",
            ):
                cmor.cmorize(
                    info,
                    variable,
                    bad_interval_axes,
                    np.ones((3, 2, 2), dtype="f4"),
                    path=Path(tmp_dir) / "invalid-interval.nc",
                )

    def test_axis_validation_rejects_bad_values_and_accepts_flat_bounds(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            variable = self.project.variable(
                "tos_tavg-u-hxy-sea",
                table_id="ocean",
            )
            info = self.project.dataset_info(dataset_info(Path(tmp_dir)))

            flat_bound_axes = [
                time_axis(self.project),
                self.project.axis(
                    "latitude",
                    values=[-45.0, 45.0],
                    bounds=[-90.0, 0.0, 90.0],
                ),
                self.project.axis(
                    "longitude",
                    values=[90.0, 270.0],
                    bounds=[0.0, 180.0, 360.0],
                ),
            ]
            ds = open_created_dataset(
                info,
                variable,
                flat_bound_axes,
                np.ones((2, 2, 2), dtype="f4"),
            )
            self.assertEqual(ds["lat_bnds"].shape, (2, 2))

            with self.assertRaisesRegex(
                cmor.AxisValidationError,
                "valid_min",
            ):
                self.project.axis(
                    "latitude",
                    values=[-95.0, 45.0],
                    bounds=[[-100.0, 0.0], [0.0, 90.0]],
                )

            bad_lat_axes = [
                time_axis(self.project),
                cmor.Axis(
                    name="latitude",
                    values=[-95.0, 45.0],
                    bounds=[[-100.0, 0.0], [0.0, 90.0]],
                    units="degrees_north",
                    standard_name="latitude",
                    axis="Y",
                    valid_min=-90.0,
                    valid_max=90.0,
                    out_name="lat",
                ),
                self.project.axis(
                    "longitude",
                    values=[90.0, 270.0],
                    bounds=[[0.0, 180.0], [180.0, 360.0]],
                ),
            ]
            with self.assertRaisesRegex(
                cmor.AxisValidationError,
                "valid_min",
            ):
                cmor.cmorize(
                    info,
                    variable,
                    bad_lat_axes,
                    np.ones((2, 2, 2), dtype="f4"),
                    path=Path(tmp_dir) / "invalid-lat.nc",
                )

    def test_time_interval_uses_cftime_with_numeric_fallback(self):
        with mock.patch.object(
            time_utils.cftime,
            "num2date",
            wraps=time_utils.cftime.num2date,
        ) as num2date:
            intervals = axis_validation.time_interval_days(
                np.asarray([0.0, 1.0, 2.0]),
                "months since 2001-01-01",
                "360_day",
            )

        self.assertTrue(num2date.called)
        np.testing.assert_allclose(intervals, [30.0, 30.0])

        with mock.patch.object(
            time_utils.cftime,
            "num2date",
            side_effect=ValueError("unsupported units"),
        ):
            fallback_intervals = axis_validation.time_interval_days(
                np.asarray([0.0, 1.0]),
                "years since 2001-01-01",
                "standard",
            )

        np.testing.assert_allclose(fallback_intervals, [365.0])

    def test_variable_value_validation_matches_cmor_nan_and_range_checks(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            info = cmor.DatasetInfo.from_prepared(dataset_info(Path(tmp_dir)))
            axis = cmor.Axis(
                name="time",
                calendar="standard",
                frequency="day",
                values=[0.0, 1.0, 2.0],
            )
            variable = cmor.Variable(
                name="sample",
                dimensions=["time"],
                table_id="Amon",
                valid_min=0.0,
                valid_max=10.0,
                missing_value=np.float32(1.0e20),
            )

            with self.assertRaisesRegex(
                cmor.VariableValidationError,
                "1 values were NaNs",
            ):
                cmor.cmorize(
                    info,
                    variable,
                    [axis],
                    np.asarray([1.0, np.nan, 2.0], dtype="f4"),
                    path=Path(tmp_dir) / "nan-values.nc",
                )

            with self.assertWarnsRegex(
                RuntimeWarning,
                "lower than minimum valid value",
            ):
                ds = open_created_dataset(
                    info,
                    variable,
                    [axis],
                    np.asarray([1.0, -1.0, 1.0e20], dtype="f4"),
                )

            self.assertEqual(ds["sample"].shape, (3,))

    def test_variable_absolute_mean_validation_matches_cmor_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            info = cmor.DatasetInfo.from_prepared(dataset_info(Path(tmp_dir)))
            axis = cmor.Axis(
                name="time",
                calendar="standard",
                frequency="day",
                values=[0.0, 1.0, 2.0],
            )
            variable = cmor.Variable(
                name="sample",
                dimensions=["time"],
                table_id="Amon",
                ok_min_mean_abs=10.0,
                ok_max_mean_abs=20.0,
            )

            with self.assertWarnsRegex(
                RuntimeWarning,
                "lower than minimum allowed",
            ):
                open_created_dataset(
                    info,
                    variable,
                    [axis],
                    np.asarray([5.0, 5.0, 5.0], dtype="f4"),
                )

            with self.assertRaisesRegex(
                cmor.VariableValidationError,
                "greater by more than an order of magnitude",
            ):
                cmor.cmorize(
                    info,
                    variable,
                    [axis],
                    np.asarray([250.0, 250.0, 250.0], dtype="f4"),
                    path=Path(tmp_dir) / "large-values.nc",
                )

    def test_zfactor_value_validation_uses_cmor_variable_checks(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            info = cmor.DatasetInfo.from_prepared(dataset_info(Path(tmp_dir)))
            axis = cmor.Axis(
                name="time",
                calendar="standard",
                frequency="day",
                values=[0.0, 1.0, 2.0],
            )
            variable = cmor.Variable(name="sample", dimensions=["time"])
            zfactor = cmor.ZFactor(
                name="ps",
                values=[1.0, np.nan, 2.0],
                dimensions=["time"],
                valid_min=0.0,
                table_entry="formula_terms",
            )

            with self.assertRaisesRegex(
                cmor.VariableValidationError,
                "ps.*1 values were NaNs",
            ):
                cmor.cmorize(
                    info,
                    variable,
                    [axis],
                    np.ones(3, dtype="f4"),
                    zfactors=[zfactor],
                    path=Path(tmp_dir) / "nan-zfactor.nc",
                )

            with self.assertWarnsRegex(
                RuntimeWarning,
                "ps.*lower than minimum valid value",
            ):
                open_created_dataset(
                    info,
                    variable,
                    [axis],
                    np.ones(3, dtype="f4"),
                    zfactors=[zfactor.updated(values=[1.0, -1.0, 2.0])],
                )

    def test_grid_mapping_parameters_match_cmor_range_checks(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            info = cmor.DatasetInfo.from_prepared(dataset_info(Path(tmp_dir)))
            variable = cmor.Variable(
                name="sample",
                dimensions=["time", "y", "x"],
            )
            axes = [
                cmor.Axis(
                    name="time", calendar="standard", frequency="mon", values=[0.0]
                ),
                cmor.Axis(name="y", values=[0.0]),
                cmor.Axis(name="x", values=[0.0]),
            ]
            grid = cmor.Grid(
                grid_mapping_name="stereographic",
                params={
                    "latitude_of_projection_origin": [100.0, "degrees_north"],
                    "longitude_of_projection_origin": [200.0, "degrees_east"],
                    "scale_factor_at_projection_origin": -1.0,
                    "false_easting": [10.0, "m"],
                },
            )

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                ds = open_created_dataset(
                    info,
                    variable,
                    axes,
                    np.ones((1, 1, 1), dtype="f4"),
                    grid=grid,
                    path=Path(tmp_dir) / "invalid-grid.nc",
                )

            messages = [str(item.message) for item in caught]
            self.assertTrue(
                any("between -90 and 90" in message for message in messages)
            )
            self.assertTrue(
                any("between -180 and 180" in message for message in messages)
            )
            self.assertTrue(any("must be positive" in message for message in messages))
            self.assertNotIn("latitude_of_projection_origin", ds["crs"].attrs)
            self.assertNotIn("longitude_of_projection_origin", ds["crs"].attrs)
            self.assertNotIn("scale_factor_at_projection_origin", ds["crs"].attrs)
            self.assertEqual(ds["crs"].attrs["false_easting"], 10.0)

    def test_grid_mapping_name_must_be_cf_valid_for_direct_grid(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            info = cmor.DatasetInfo.from_prepared(dataset_info(Path(tmp_dir)))
            variable = cmor.Variable(
                name="sample",
                dimensions=["time", "y", "x"],
            )
            axes = [
                cmor.Axis(
                    name="time", calendar="standard", frequency="mon", values=[0.0]
                ),
                cmor.Axis(name="y", values=[0.0]),
                cmor.Axis(name="x", values=[0.0]),
            ]
            grid = cmor.Grid(
                grid_mapping_name="not_a_cf_mapping",
                params={"false_easting": 10.0},
            )

            with self.assertRaisesRegex(cmor.TableValidationError, "CF-1.12"):
                cmor.cmorize(
                    info,
                    variable,
                    axes,
                    np.ones((1, 1, 1), dtype="f4"),
                    grid=grid,
                )

    def test_scalar_height_and_pressure_level_patterns(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            base_info = dataset_info(Path(tmp_dir))
            scalar_variable = self.project.variable(
                "tas_tavg-h2m-hxy-u",
                table_id="atmos",
            )
            scalar_axes = self.project._scalar_axes_for(scalar_variable)
            self.assertEqual(scalar_variable.variable_id, "tas")
            self.assertEqual([axis.name for axis in scalar_axes], ["height2m"])
            self.assertEqual(scalar_axes[0].values, [2.0])

            axes = [
                time_axis(self.project),
                self.project.axis(
                    "height2m",
                    values=[2.0],
                    scalar=True,
                ),
                *horizontal_axes(self.project),
            ]
            variable = self.project.variable("tas_tavg-h2m-hxy-u", table_id="atmos")
            info = self.project.dataset_info(base_info)

            ds = open_created_dataset(
                info,
                variable,
                axes,
                np.ones((2, 2, 2), dtype="f4"),
            )

            self.assertEqual(ds["tas"].dims, ("time", "lat", "lon"))
            self.assertEqual(ds["height"].shape, ())
            self.assertEqual(ds["height"].attrs["units"], "m")
            self.assertEqual(ds["tas"].attrs["coordinates"], "height")
            self.assertNotIn("coordinates", ds["time_bnds"].attrs)

            plev_axes = [
                time_axis(self.project),
                self.project.axis(
                    "plev19",
                    values=[
                        100000.0,
                        92500.0,
                        85000.0,
                        70000.0,
                        60000.0,
                        50000.0,
                        40000.0,
                        30000.0,
                        25000.0,
                        20000.0,
                        15000.0,
                        10000.0,
                        7000.0,
                        5000.0,
                        3000.0,
                        2000.0,
                        1000.0,
                        500.0,
                        100.0,
                    ],
                    units="Pa",
                    positive="down",
                ),
                *horizontal_axes(self.project),
            ]
            plev_variable = self.project.variable(
                "ta_tavg-p19-hxy-air",
                table_id="atmos",
            )
            plev_info = self.project.dataset_info(base_info)
            plev_ds = open_created_dataset(
                plev_info,
                plev_variable,
                plev_axes,
                np.ones((2, 19, 2, 2), dtype="f4"),
            )

            self.assertEqual(plev_ds["ta"].dims, ("time", "plev", "lat", "lon"))
            self.assertEqual(plev_ds["plev"].attrs["positive"], "down")

    def test_coordinate_variables_and_bounds_have_no_fill_value(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "created.nc"
            info = self.project.dataset_info(dataset_info(Path(tmp_dir)))
            axes = [
                time_axis(self.project),
                self.project.axis("height2m", values=[2.0], scalar=True),
                *horizontal_axes(self.project),
            ]
            variable = self.project.variable("tas_tavg-h2m-hxy-u", table_id="atmos")
            cmor.cmorize(
                info,
                variable,
                axes,
                np.ones((2, 2, 2), dtype="f4"),
                path=tmp_path,
            )

            with Dataset(tmp_path) as output:
                for name in (
                    "time",
                    "time_bnds",
                    "lat",
                    "lat_bnds",
                    "lon",
                    "lon_bnds",
                    "height",
                ):
                    self.assertNotIn("_FillValue", output.variables[name].ncattrs())
                self.assertIn("_FillValue", output.variables["tas"].ncattrs())

    def test_hybrid_sigma_zfactors_are_written(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            base_info = dataset_info(Path(tmp_dir))
            axes = [
                time_axis(self.project),
                self.project.axis(
                    "standard_hybrid_sigma",
                    values=[0.9, 0.1],
                    bounds=[[1.0, 0.5], [0.5, 0.0]],
                ),
                *horizontal_axes(self.project),
            ]
            variable = self.project.variable(
                "tnhusscpbl_tavg-al-hxy-u",
                table_id="atmos",
            )
            info = self.project.dataset_info(base_info)
            zfactors = [
                self.project.zfactor(
                    "a",
                    values=[0.9, 0.1],
                    bounds=[[1.0, 0.5], [0.5, 0.0]],
                ),
                self.project.zfactor(
                    "b",
                    values=[0.9, 0.1],
                    bounds=[[1.0, 0.5], [0.5, 0.0]],
                ),
                self.project.zfactor("p0", values=100000.0),
                self.project.zfactor(
                    "ps",
                    values=np.ones((2, 2, 2), dtype="f4") * 99000.0,
                ),
            ]

            ds = open_created_dataset(
                info,
                variable,
                axes,
                np.ones((2, 2, 2, 2), dtype="f4"),
                zfactors=zfactors,
            )

            self.assertEqual(ds["tnhusscpbl"].dims, ("time", "lev", "lat", "lon"))
            self.assertEqual(
                ds["lev"].attrs["formula_terms"], "p0: p0 a: a b: b ps: ps"
            )
            self.assertEqual(
                ds["lev"].attrs["formula"],
                "p = a*p0 + b*ps",
            )
            self.assertEqual(
                ds["a"].attrs["long_name"],
                "vertical coordinate formula term: a",
            )
            self.assertIn("p0", ds.variables)
            self.assertEqual(ds["p0"].attrs["units"], "Pa")
            self.assertEqual(ds["a_bnds"].dims, ("lev", "bnds"))
            self.assertEqual(ds["ps"].dims, ("time", "lat", "lon"))
            self.assertEqual(
                ds["lev_bnds"].attrs["formula_terms"],
                "p0: p0 a: a_bnds b: b_bnds ps: ps",
            )

    def test_hybrid_sigma_zfactor_without_bounds_rejected(self):
        # The table's z_bounds_factors name a_bnds, so a needs bounds.
        with tempfile.TemporaryDirectory() as tmp_dir:
            info = self.project.dataset_info(dataset_info(Path(tmp_dir)))
            axes = [
                time_axis(self.project),
                self.project.axis(
                    "standard_hybrid_sigma",
                    values=[0.9, 0.1],
                    bounds=[[1.0, 0.5], [0.5, 0.0]],
                ),
                *horizontal_axes(self.project),
            ]
            variable = self.project.variable(
                "tnhusscpbl_tavg-al-hxy-u", table_id="atmos"
            )
            zfactors = [
                self.project.zfactor("a", values=[0.9, 0.1]),
                self.project.zfactor(
                    "b", values=[0.9, 0.1], bounds=[[1.0, 0.5], [0.5, 0.0]]
                ),
                self.project.zfactor("p0", values=100000.0),
                self.project.zfactor(
                    "ps", values=np.ones((2, 2, 2), dtype="f4") * 99000.0
                ),
            ]

            with self.assertRaisesRegex(ValueError, "not in the dataset: 'a_bnds'"):
                cmor.cmorize(
                    info,
                    variable,
                    axes,
                    np.ones((2, 2, 2, 2), dtype="f4"),
                    zfactors=zfactors,
                    path=Path(tmp_dir) / "out.nc",
                )

    def test_land_use_fraction_time_point_axis(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            base_info = dataset_info(Path(tmp_dir))
            axes = [
                self.project.axis(
                    "time1",
                    calendar="standard",
                    frequency="mon",
                    values=[15.0, 45.0],
                    units="days since 2000-01-01",
                ),
                self.project.axis(
                    "landuse",
                    values=[
                        "primary_and_secondary_land",
                        "pastures",
                        "crops",
                        "urban",
                    ],
                    units="1",
                ),
                *horizontal_axes(self.project),
            ]
            variable = self.project.variable(
                "fracLut_tpt-u-hxy-u",
                table_id="land",
            )
            info = self.project.dataset_info(base_info)

            ds = open_created_dataset(
                info,
                variable,
                axes,
                np.ones((2, 4, 2, 2), dtype="f4"),
            )

            self.assertEqual(ds["fracLut"].dims, ("time", "landuse", "lat", "lon"))
            self.assertEqual(
                ds["landuse"].values.tolist(),
                ["primary_and_secondary_land", "pastures", "crops", "urban"],
            )
            self.assertEqual(ds["fracLut"].attrs["temporal_label"], "tpt")

    def test_basin_axis_and_projected_grid_metadata(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            base_info = dataset_info(Path(tmp_dir))
            basin_axes = [
                time_axis(self.project),
                self.project.axis(
                    "basin",
                    values=[
                        "atlantic_arctic_ocean",
                        "indian_pacific_ocean",
                        "global_ocean",
                    ],
                    auxiliary_name="sector",
                    auxiliary_attrs={"long_name": "ocean basin"},
                ),
                self.project.axis(
                    "latitude",
                    values=[-30.0, 30.0],
                    bounds=[[-60.0, 0.0], [0.0, 60.0]],
                ),
            ]
            basin_variable = self.project.variable(
                "htovgyre_tavg-u-hyb-sea",
                table_id="ocean",
            )
            basin_info = self.project.dataset_info(base_info)

            basin_path = Path(tmp_dir) / "basin.nc"
            cmor.cmorize(
                basin_info,
                basin_variable,
                basin_axes,
                np.ones((2, 3, 2), dtype="f4"),
                path=basin_path,
            )
            with xr.open_dataset(
                basin_path, decode_times=False, decode_coords=False
            ) as opened:
                basin_ds = opened.load()

            self.assertEqual(basin_ds["htovgyre"].dims, ("time", "basin", "lat"))
            self.assertEqual(basin_ds["htovgyre"].attrs["coordinates"], "sector")
            self.assertEqual(basin_ds["sector"].dtype, np.dtype("S21"))
            self.assertEqual(
                [value.decode("utf-8") for value in basin_ds["sector"].values],
                [
                    "atlantic_arctic_ocean",
                    "indian_pacific_ocean",
                    "global_ocean",
                ],
            )
            with Dataset(basin_path) as output:
                sector = output.variables["sector"]
                self.assertEqual(sector.datatype, np.dtype("S1"))
                self.assertEqual(sector.dimensions, ("basin", "string21"))
                self.assertEqual(sector[:].shape, (3, 21))
                self.assertEqual(
                    basin_ds["sector"].values.tolist(),
                    [
                        b"atlantic_arctic_ocean",
                        b"indian_pacific_ocean",
                        b"global_ocean",
                    ],
                )

            grid_axes = [
                time_axis(self.project),
                *horizontal_axes(self.project),
            ]
            grid_variable = self.project.variable(
                "siconc_tavg-u-hxy-u",
                table_id="seaIce",
            )
            grid_info = self.project.dataset_info(base_info)
            grid = cmor.Grid(
                grid_mapping_name="lambert_azimuthal_equal_area",
                params={"latitude_of_projection_origin": [90.0, "degrees_north"]},
            )

            grid_ds = open_created_dataset(
                grid_info,
                grid_variable,
                grid_axes,
                np.ones((2, 2, 2), dtype="f4"),
                grid=grid,
            )

            self.assertEqual(grid_ds["siconc"].dims, ("time", "lat", "lon"))
            self.assertEqual(grid_ds["siconc"].attrs["grid_mapping"], "crs")
            self.assertEqual(
                grid_ds["crs"].attrs["grid_mapping_name"],
                "lambert_azimuthal_equal_area",
            )

    def test_grid_dimensions_override_table_variable_dimensions(self):
        axes = [
            cmor.Axis(name="time", calendar="standard", frequency="mon", values=[15.0]),
            cmor.Axis(name="x", values=[0.0, 1.0]),
            cmor.Axis(name="y", values=[2.0, 3.0]),
            cmor.Axis(
                name="latitude",
                values=[[10.0, 20.0], [30.0, 40.0]],
                dimensions=["x", "y"],
                auxiliary=True,
            ),
            cmor.Axis(
                name="longitude",
                values=[[100.0, 110.0], [120.0, 130.0]],
                dimensions=["x", "y"],
                auxiliary=True,
            ),
        ]
        variable = cmor.Variable(
            name="sample",
            dimensions=["time", "latitude", "longitude"],
        )
        info = cmor.DatasetInfo.from_prepared(
            {"frequency": "mon"},
        )
        grid = cmor.Grid(dimensions=["x", "y"])

        ds = open_created_dataset(
            info,
            variable,
            axes,
            np.ones((1, 2, 2), dtype="f4"),
            grid=grid,
        )

        self.assertEqual(ds["sample"].dims, ("time", "x", "y"))

    def test_grid_owns_latitude_longitude_coordinates_and_vertices(self):
        """Test that Grid can own lat/lon arrays and create auxiliary
        coordinates.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            latitude = np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], dtype="f8")
            longitude = np.array(
                [[100.0, 110.0, 120.0], [130.0, 140.0, 150.0]], dtype="f8"
            )
            latitude_vertices = np.array(
                [
                    [
                        [9.0, 11.0, 11.0, 9.0],
                        [19.0, 21.0, 21.0, 19.0],
                        [29.0, 31.0, 31.0, 29.0],
                    ],
                    [
                        [39.0, 41.0, 41.0, 39.0],
                        [49.0, 51.0, 51.0, 49.0],
                        [59.0, 61.0, 61.0, 59.0],
                    ],
                ],
                dtype="f8",
            )
            longitude_vertices = np.array(
                [
                    [
                        [99.0, 101.0, 101.0, 99.0],
                        [109.0, 111.0, 111.0, 109.0],
                        [119.0, 121.0, 121.0, 119.0],
                    ],
                    [
                        [129.0, 131.0, 131.0, 129.0],
                        [139.0, 141.0, 141.0, 139.0],
                        [149.0, 151.0, 151.0, 149.0],
                    ],
                ],
                dtype="f8",
            )

            base_info = dataset_info(Path(tmp_dir))
            variable = self.project.variable(
                "tos_tavg-u-hxy-sea",
                table_id="ocean",
                missing_value=np.float32(1.0e20),
            )
            info = self.project.dataset_info(base_info)
            axes = [
                self.project.axis(
                    "time",
                    calendar="standard",
                    frequency="mon",
                    values=[15.5],
                    bounds=[0.0, 31.0],
                    units="days since 2000-01-01",
                ),
                cmor.Axis(name="y", values=[2.0, 3.0]),
                cmor.Axis(name="x", values=[0.0, 1.0, 2.0]),
            ]
            grid = self.project.grid(
                dimensions=["y", "x"],
                grid_mapping_name="lambert_azimuthal_equal_area",
                params={
                    "latitude_of_projection_origin": [90.0, "degrees_north"],
                    "longitude_of_projection_origin": [0.0, "degrees_east"],
                },
                latitude=latitude,
                longitude=longitude,
                latitude_vertices=latitude_vertices,
                longitude_vertices=longitude_vertices,
            )

            ds = open_created_dataset(
                info,
                variable,
                axes,
                np.ones((1, 2, 3), dtype="f4"),
                grid=grid,
            )

            # Verify lat/lon auxiliary coordinates were created
            self.assertIn("latitude", ds.variables)
            self.assertIn("longitude", ds.variables)
            self.assertEqual(ds["tos"].dims, ("time", "y", "x"))
            self.assertEqual(ds["latitude"].dims, ("y", "x"))
            self.assertEqual(ds["longitude"].dims, ("y", "x"))
            np.testing.assert_array_equal(ds["latitude"].values, latitude)
            np.testing.assert_array_equal(ds["longitude"].values, longitude)

            # Verify vertices were created
            self.assertIn("vertices_latitude", ds.data_vars)
            self.assertIn("vertices_longitude", ds.data_vars)
            self.assertEqual(ds["vertices_latitude"].dims, ("y", "x", "vertices"))
            self.assertEqual(ds["vertices_longitude"].dims, ("y", "x", "vertices"))
            np.testing.assert_array_equal(
                ds["vertices_latitude"].values, latitude_vertices
            )
            np.testing.assert_array_equal(
                ds["vertices_longitude"].values, longitude_vertices
            )

            # Verify grid mapping was created
            self.assertIn("crs", ds.data_vars)
            self.assertEqual(
                ds["crs"].attrs["grid_mapping_name"],
                "lambert_azimuthal_equal_area",
            )

            # Verify coordinates attribute includes lat/lon
            self.assertIn("latitude", ds["tos"].attrs["coordinates"])
            self.assertIn("longitude", ds["tos"].attrs["coordinates"])

            # Verify grid coordinate table attributes are applied
            self.assertEqual(ds["latitude"].attrs["units"], "degrees_north")
            self.assertEqual(ds["latitude"].attrs["standard_name"], "latitude")
            self.assertEqual(ds["longitude"].attrs["units"], "degrees_east")
            self.assertEqual(ds["longitude"].attrs["standard_name"], "longitude")

            # Verify 'axis' attribute NOT present (grid coords are auxiliary)
            self.assertNotIn("axis", ds["latitude"].attrs)
            self.assertNotIn("axis", ds["longitude"].attrs)

    def test_filename_time_ranges_follow_cmor_frequency_formats(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            base_info = dataset_info(Path(tmp_dir))
            base_info.update({
                "output_file_template": (
                    "<variable_id>_<frequency>_<source_id>_<variant_label>"
                ),
                "output_path_template": "<activity_id>",
                "version": "v20200101",
            })
            variable = cmor.Variable(name="sample", dimensions=["time"])

            cases = [
                (
                    "yr",
                    [182.5, 547.5],
                    "days since 2000-01-01 00:00:00",
                    "sample_yr_CNRM-ESM2-1e_r9i1p1f3_2000-2001.nc",
                ),
                (
                    "day",
                    [0.9999999, 1.9999999],
                    "days since 1960-01-01 00:00:00",
                    "sample_day_CNRM-ESM2-1e_r9i1p1f3_19600102-19600103.nc",
                ),
                (
                    "1hr",
                    [12.6, 77.4],
                    "minutes since 2000-01-01 00:00:00",
                    "sample_1hr_CNRM-ESM2-1e_r9i1p1f3_200001010013-200001010117.nc",
                ),
                (
                    "subhr",
                    [750.4, 2250.6],
                    "seconds since 2000-01-01 00:00:00",
                    "sample_subhr_CNRM-ESM2-1e_r9i1p1f3_"
                    "20000101001230-20000101003731.nc",
                ),
            ]
            for frequency, values, units, expected_name in cases:
                info = cmor.DatasetInfo.from_prepared(
                    base_info,
                )
                axes = [
                    cmor.Axis(
                        name="time",
                        calendar="standard",
                        frequency=frequency,
                        values=values,
                        units=units,
                        standard_name="time",
                        axis="T",
                    )
                ]
                ds = open_created_dataset(info, variable, axes, np.ones(2, dtype="f4"))

                self.assertEqual(
                    build_output_path(info, variable, ds=ds).name,
                    expected_name,
                )

    def test_climatology_time_axis_uses_cmor_bounds_and_name(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            raw_info = dataset_info(Path(tmp_dir))
            raw_info.update({
                "output_file_template": "<variable_id>_<frequency>",
                "output_path_template": "<activity_id>",
            })
            axes = [
                cmor.Axis(
                    name="time2",
                    calendar="360_day",
                    frequency="mon",
                    values=[15.0, 45.0],
                    bounds=[[0.0, 31.0], [31.0, 60.0]],
                    units="days since 2018",
                    standard_name="time",
                    axis="T",
                    climatology="yes",
                    out_name="time",
                )
            ]
            variable = cmor.Variable(name="co2_tclm-u-hm-u", dimensions=["time2"])
            info = cmor.DatasetInfo.from_prepared(raw_info)

            ds = open_created_dataset(info, variable, axes, np.ones(2, dtype="f4"))

            self.assertEqual(ds["time"].attrs["climatology"], "climatology_bnds")
            self.assertNotIn("bounds", ds["time"].attrs)
            self.assertEqual(ds["climatology_bnds"].dims, ("time", "bnds"))
            self.assertEqual(
                build_output_path(info, variable, ds=ds).name,
                "co2_mon_201801-201802.nc",
            )


class GlobalAttributeDefaultsTest(unittest.TestCase):
    """Tests for global attribute defaults added by our changes.

    Covers: history, title, description, cmor_version, CF-1.12 Conventions,
    tracking_prefix suppressed, experiment-internal CV fields suppressed,
    valid_min/valid_max absent from coordinate attrs.
    """

    def setUp(self):
        self.project = cmip7_project("tables/CMIP7_ocean.json")

    def _make_dataset(self, tmp_path):
        variable = self.project.variable("tos_tavg-u-hxy-sea", table_id="ocean")
        info = self.project.dataset_info(dataset_info(Path(tmp_path)))
        ds = open_created_dataset(
            info,
            variable,
            [time_axis(self.project), *horizontal_axes(self.project)],
            np.ones((2, 2, 2), dtype="f4"),
        )
        return ds

    def test_history_attribute_is_written(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds = self._make_dataset(tmp_dir)
        self.assertIn("history", ds.attrs)
        self.assertIn("CMOR rewrote data", ds.attrs["history"])

    def test_history_contains_creation_date_prefix(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds = self._make_dataset(tmp_dir)
        # history must start with an ISO-8601 timestamp ending in Z

        self.assertRegex(
            ds.attrs["history"],
            r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
        )

    def test_title_attribute_is_written(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds = self._make_dataset(tmp_dir)
        self.assertEqual(ds.attrs["title"], "CNRM-ESM2-1e output prepared for CMIP7")

    def test_title_uses_source_id_and_mip_era(self):
        """title should reflect the actual source_id in the dataset."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            variable = self.project.variable("tos_tavg-u-hxy-sea", table_id="ocean")
            raw = dataset_info(Path(tmp_dir))
            raw["source_id"] = "CNRM-ESM2-1e"
            info = self.project.dataset_info(raw)
            ds = open_created_dataset(
                info,
                variable,
                [time_axis(self.project), *horizontal_axes(self.project)],
                np.ones((2, 2, 2), dtype="f4"),
            )
        self.assertIn("CNRM-ESM2-1e", ds.attrs["title"])
        self.assertIn("CMIP7", ds.attrs["title"])

    def test_description_attribute_from_experiment_cv(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds = self._make_dataset(tmp_dir)
        # The amip experiment has a description in the CV
        self.assertIn("description", ds.attrs)
        self.assertIsInstance(ds.attrs["description"], str)
        self.assertGreater(len(ds.attrs["description"]), 0)

    def test_cmor_version_attribute_is_written(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds = self._make_dataset(tmp_dir)
        self.assertIn("cmor_version", ds.attrs)

    def test_cmor4_version_attribute_is_not_written(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds = self._make_dataset(tmp_dir)
        self.assertNotIn("cmor4_version", ds.attrs)

    def test_cmor_version_matches_package_version(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds = self._make_dataset(tmp_dir)
        self.assertEqual(ds.attrs["cmor_version"], cmor.__version__)

    def test_conventions_defaults_to_cf_1_12(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds = self._make_dataset(tmp_dir)
        self.assertEqual(ds.attrs["Conventions"], "CF-1.12")

    def test_tracking_prefix_not_in_global_attrs(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds = self._make_dataset(tmp_dir)
        self.assertNotIn("tracking_prefix", ds.attrs)

    def test_experiment_internal_fields_not_in_global_attrs(self):
        """end_year, start_year, tier, min_number_yrs_per_sim are CV bookkeeping
        fields that should not appear in the output file."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds = self._make_dataset(tmp_dir)
        for key in ("end_year", "start_year", "tier", "min_number_yrs_per_sim"):
            self.assertNotIn(
                key, ds.attrs, msg=f"{key!r} should not be in global attrs"
            )

    def test_coordinate_attrs_do_not_include_valid_min_max(self):
        """valid_min and valid_max are validation-only bounds; they should not
        be written as NetCDF attributes on coordinate variables."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds = self._make_dataset(tmp_dir)
        for coord in ("lat", "lon"):
            self.assertNotIn(
                "valid_min", ds[coord].attrs, msg=f"valid_min should not be on {coord}"
            )
            self.assertNotIn(
                "valid_max", ds[coord].attrs, msg=f"valid_max should not be on {coord}"
            )


class TableInfoTest(unittest.TestCase):
    """Tests for table_info generation in tables.py._add_table_header_defaults."""

    def setUp(self):
        self.project = cmip7_project("tables/CMIP7_ocean.json")

    def _table_file(self) -> Path:
        entry = self.project.variable_table.entries["tos_tavg-u-hxy-sea"]
        assert entry.table_file is not None
        return entry.table_file

    def _axes(self):
        return [time_axis(self.project), *horizontal_axes(self.project)]

    def _make_dataset(self, tmp_path):
        variable = self.project.variable("tos_tavg-u-hxy-sea", table_id="ocean")
        info = self.project.dataset_info(dataset_info(Path(tmp_path)))
        return open_created_dataset(
            info,
            variable,
            self._axes(),
            np.ones((2, 2, 2), dtype="f4"),
        )

    def test_table_info_includes_filename(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds = self._make_dataset(tmp_dir)
        self.assertIn("Name: CMIP7_ocean.json;", ds.attrs["table_info"])

    def test_table_info_includes_creation_date(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds = self._make_dataset(tmp_dir)
        self.assertIn("Creation Date:(", ds.attrs["table_info"])

    def test_table_info_date_is_the_header_table_date(self):
        table_file = self._table_file()
        header = json.loads(table_file.read_text())["Header"]
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds = self._make_dataset(tmp_dir)
        self.assertIn(
            f"Creation Date:({header['table_date']}) MD5:", ds.attrs["table_info"]
        )

    def test_table_info_does_not_depend_on_file_modification_time(self):
        table_file = self._table_file()
        with tempfile.TemporaryDirectory() as tmp_dir:
            before = self._make_dataset(tmp_dir).attrs["table_info"]
        stat = table_file.stat()
        try:
            os.utime(table_file, (stat.st_atime, stat.st_mtime - 86400 * 365))
            with tempfile.TemporaryDirectory() as tmp_dir:
                after = self._make_dataset(tmp_dir).attrs["table_info"]
        finally:
            os.utime(table_file, (stat.st_atime, stat.st_mtime))
        self.assertEqual(after, before)

    def test_table_info_without_header_table_date_omits_the_date(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            table_file = tmp_path / "Undated.json"
            table_file.write_text(
                json.dumps({
                    "Header": {"table_id": "undated"},
                    "variable_entry": {"tas": {"dimensions": "time", "units": "K"}},
                })
            )
            info = build_table_info(table_file)
        self.assertRegex(info, r"^Name: Undated.json; MD5:[0-9a-f]{32}$")

    def test_table_info_includes_md5_hash(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ds = self._make_dataset(tmp_dir)
        # MD5 is a 32-character hex string
        self.assertRegex(ds.attrs["table_info"], r"MD5:[0-9a-f]{32}")

    def test_table_info_set_during_dataset_creation_not_dataset_info(self):
        """table_info should be computed in dataset_for_variable (cmorize),
        not during dataset_info() when no variable is known yet."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            info = self.project.dataset_info(dataset_info(Path(tmp_dir)))
        # Not present until dataset creation knows the variable table.
        self.assertIsNone(info.to_dict().get("table_info"))

    def test_table_info_not_overwritten_if_user_supplied(self):
        """
        User-provided table_info should not be overwritten by the auto-generated one.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            variable = self.project.variable("tos_tavg-u-hxy-sea", table_id="ocean")
            raw = dataset_info(Path(tmp_dir))
            raw["table_info"] = "custom table info"
            info = self.project.dataset_info(raw)
            ds = open_created_dataset(
                info,
                variable,
                self._axes(),
                np.ones((2, 2, 2), dtype="f4"),
            )
        self.assertEqual(ds.attrs["table_info"], "custom table info")


class ScalarZfactorTest(unittest.TestCase):
    """Tests for p0-style scalar zfactor handling.

    CMOR3 accepts a size-1 array for scalar formula terms (dimensions: "").
    CMOR should do the same and squeeze the value to a 0-d variable.
    """

    def setUp(self):
        self.project = cmip7_project("tables/CMIP7_atmos.json")

    def _make_hybrid_ds(self, p0_values):
        with tempfile.TemporaryDirectory() as tmp_dir:
            axes = [
                time_axis(self.project),
                self.project.axis(
                    "standard_hybrid_sigma",
                    values=[0.9, 0.1],
                    bounds=[[1.0, 0.5], [0.5, 0.0]],
                ),
                *horizontal_axes(self.project),
            ]
            variable = self.project.variable(
                "tnhusscpbl_tavg-al-hxy-u", table_id="atmos"
            )
            info = self.project.dataset_info(dataset_info(Path(tmp_dir)))
            zfactors = [
                self.project.zfactor(
                    "a", values=[0.9, 0.1], bounds=[[1.0, 0.5], [0.5, 0.0]]
                ),
                self.project.zfactor(
                    "b", values=[0.9, 0.1], bounds=[[1.0, 0.5], [0.5, 0.0]]
                ),
                self.project.zfactor("p0", values=p0_values),
                self.project.zfactor(
                    "ps", values=np.ones((2, 2, 2), dtype="f4") * 99000.0
                ),
            ]
            return open_created_dataset(
                info,
                variable,
                axes,
                np.ones((2, 2, 2, 2), dtype="f4"),
                zfactors=zfactors,
            )

    def test_scalar_p0_as_true_scalar_is_accepted(self):
        """Existing behaviour: a Python float is accepted."""
        ds = self._make_hybrid_ds(100000.0)
        self.assertEqual(ds["p0"].dims, ())
        self.assertAlmostEqual(float(ds["p0"].values), 100000.0)

    def test_scalar_p0_as_size1_array_is_accepted(self):
        """CMOR3-compat: np.array([100000.0]) (shape (1,)) must not raise."""
        ds = self._make_hybrid_ds(np.array([100000.0]))
        self.assertIn("p0", ds.variables)

    def test_scalar_p0_size1_array_is_squeezed_to_0d(self):
        """A size-1 array for a scalar term must be written as a 0-d variable."""
        ds = self._make_hybrid_ds(np.array([100000.0]))
        self.assertEqual(
            ds["p0"].dims, (), "p0 should be dimensionless (0-d) in the output"
        )

    def test_scalar_p0_size1_array_preserves_value(self):
        ds = self._make_hybrid_ds(np.array([100000.0]))
        self.assertAlmostEqual(float(ds["p0"].values), 100000.0)

    def test_scalar_p0_multi_element_array_raises(self):
        """A multi-element array for a scalar term must be rejected."""
        with self.assertRaises((cmor.exceptions.TableValidationError, ValueError)):
            self._make_hybrid_ds(np.array([100000.0, 101325.0]))


if __name__ == "__main__":
    unittest.main()
