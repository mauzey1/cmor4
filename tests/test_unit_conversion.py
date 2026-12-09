"""Data in units that can be converted to the table's units is converted.

The expected values match what CMOR3 writes for the same inputs.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np

import cmor
from cmor.exceptions import TableValidationError
from dataset_helpers import (
    dataset_info,
    horizontal_axes,
    hybrid_axis,
    hybrid_zfactors,
    load_dataset,
    time_axis,
)
from table_helpers import cmip7_project

PLEV19_HPA = [
    1000.0, 925.0, 850.0, 700.0, 600.0, 500.0, 400.0, 300.0, 250.0, 200.0,
    150.0, 100.0, 70.0, 50.0, 30.0, 20.0, 10.0, 5.0, 1.0,
]  # fmt: skip


class UnitConversionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.project = cmip7_project()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.info = self.project.dataset_info(dataset_info(self.tmp_path))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _axes(self) -> list[cmor.Axis]:
        return [
            time_axis(self.project, values=[15.0], bounds=[[0.0, 30.0]]),
            *horizontal_axes(self.project),
        ]

    def _write(self, variable, data, axes=None, **kwargs):
        path = cmor.cmorize(
            self.info,
            variable,
            axes or self._axes(),
            data,
            path=self.tmp_path / "out.nc",
            **kwargs,
        )
        return load_dataset(path)

    def test_degC_data_written_in_K(self) -> None:
        variable = self.project.variable(
            "tas_tavg-h2m-hxy-u",
            table_id="atmos",
            units="degC",
            missing_value=np.float32(1.0e20),
        )
        data = np.array([0.0, 1.0e20, 10.0, 20.0], dtype="f4").reshape(1, 2, 2)

        ds = self._write(variable, data)

        tas = ds["tas"]
        self.assertEqual(tas.dtype, np.float32)
        np.testing.assert_allclose(
            tas.values.ravel(), [273.15, 1.0e20, 283.15, 293.15], rtol=1e-6
        )
        self.assertEqual(tas.attrs["units"], "K")
        self.assertEqual(tas.attrs["original_units"], "degC")
        self.assertEqual(
            tas.attrs["history"],
            f"{ds.attrs['creation_date']} altered by CMOR: "
            "Converted units from 'degC' to 'K'.",
        )

    def test_scaled_units_converted(self) -> None:
        variable = self.project.variable(
            "rlut_tavg-u-hxy-u", table_id="atmos", units="mW m-2"
        )
        ds = self._write(variable, np.full((1, 2, 2), 200.0, dtype="f4"))
        np.testing.assert_allclose(ds["rlut"].values, 0.2, rtol=1e-6)
        self.assertEqual(ds["rlut"].attrs["units"], "W m-2")

    def test_fraction_converted_to_percent(self) -> None:
        variable = self.project.variable(
            "clt_tavg-u-hxy-u", table_id="atmos", units="1"
        )
        ds = self._write(variable, np.full((1, 2, 2), 0.5, dtype="f4"))
        np.testing.assert_allclose(ds["clt"].values, 50.0)
        self.assertEqual(ds["clt"].attrs["units"], "%")

    def test_equal_units_not_recorded_as_converted(self) -> None:
        variable = self.project.variable(
            "rlut_tavg-u-hxy-u", table_id="atmos", units="W/m2"
        )
        ds = self._write(variable, np.full((1, 2, 2), 200.0, dtype="f4"))
        np.testing.assert_allclose(ds["rlut"].values, 200.0)
        self.assertEqual(ds["rlut"].attrs["units"], "W m-2")
        self.assertNotIn("original_units", ds["rlut"].attrs)
        self.assertNotIn("history", ds["rlut"].attrs)

    def test_incompatible_units_raise(self) -> None:
        for name, units in (("tas_tavg-h2m-hxy-u", "m"), ("pr_tavg-u-hxy-u", "mm/day")):
            with self.subTest(units=units):
                with self.assertRaisesRegex(
                    TableValidationError, "cannot be converted"
                ):
                    self.project.variable(name, table_id="atmos", units=units)

    def test_range_checks_use_table_units(self) -> None:
        """The table's limits are in its units, so data is converted first."""
        variable = self.project.variable(
            "tas_tavg-h2m-hxy-u", table_id="atmos", units="degC", valid_min=200.0
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            self._write(variable, np.zeros((1, 2, 2), dtype="f4"))
        with self.assertWarnsRegex(RuntimeWarning, "lower than minimum valid value"):
            self._write(variable, np.full((1, 2, 2), -100.0, dtype="f4"))

    def test_hand_built_variable_converted(self) -> None:
        variable = self.project.variable("tas_tavg-h2m-hxy-u", table_id="atmos")
        variable = cmor.Variable(**{**variable.to_dict(), "units": "degC"})
        ds = self._write(variable, np.zeros((1, 2, 2), dtype="f4"))
        np.testing.assert_allclose(ds["tas"].values, 273.15, rtol=1e-6)
        self.assertEqual(ds["tas"].attrs["units"], "K")
        self.assertEqual(ds["tas"].attrs["original_units"], "degC")

    def test_pressure_axis_in_hPa_written_in_Pa(self) -> None:
        plev = self.project.axis("plev19", units="hPa", values=PLEV19_HPA)
        variable = self.project.variable("ta_tavg-p19-hxy-air", table_id="atmos")
        axes = [
            time_axis(self.project, values=[15.0], bounds=[[0.0, 30.0]]),
            plev,
            *horizontal_axes(self.project),
        ]
        ds = self._write(variable, np.full((1, 19, 2, 2), 280.0, dtype="f4"), axes)
        np.testing.assert_allclose(ds["plev"].values, np.array(PLEV19_HPA) * 100.0)
        self.assertEqual(ds["plev"].attrs["units"], "Pa")
        self.assertNotIn("original_units", ds["plev"].attrs)

    def test_axis_table_values_not_scaled(self) -> None:
        """Table values are already in table units; only user values convert."""
        axis = self.project.axis("height2m", units="cm")
        self.assertEqual(axis.units, "m")
        np.testing.assert_allclose(axis.values, 2.0)
        axis = self.project.axis("height2m", units="cm", values=200.0)
        self.assertEqual(axis.units, "m")
        np.testing.assert_allclose(axis.values, 2.0)

    def test_latitude_in_radians_converted(self) -> None:
        axis = self.project.axis(
            "latitude", units="radians", values=[0.1], bounds=[[0.0, 0.2]]
        )
        self.assertEqual(axis.units, "degrees_north")
        np.testing.assert_allclose(axis.values, [np.degrees(0.1)])
        np.testing.assert_allclose(axis.bounds, [[0.0, np.degrees(0.2)]])

    def test_longitude_units_rejected_for_latitude(self) -> None:
        with self.assertRaisesRegex(TableValidationError, "cannot be converted"):
            self.project.axis("latitude", units="degrees_east", values=[0.0])

    def test_surface_pressure_in_hPa_written_in_Pa(self) -> None:
        variable = self.project.variable("tnhusscpbl_tavg-al-hxy-u", table_id="atmos")
        axes = [
            time_axis(self.project, values=[15.0], bounds=[[0.0, 30.0]]),
            hybrid_axis(self.project),
            *horizontal_axes(self.project),
        ]
        zfactors = hybrid_zfactors(self.project)[:-1] + [
            self.project.zfactor(
                "ps", units="hPa", values=np.full((1, 2, 2), 1000.0, dtype="f4")
            )
        ]
        ds = self._write(
            variable, np.zeros((1, 2, 2, 2), dtype="f4"), axes, zfactors=zfactors
        )
        np.testing.assert_allclose(ds["ps"].values, 100000.0)
        self.assertEqual(ds["ps"].attrs["units"], "Pa")
        self.assertEqual(ds["ps"].attrs["original_units"], "hPa")
        self.assertIn("Converted units from 'hPa' to 'Pa'.", ds["ps"].attrs["history"])

    def test_hand_built_zfactor_converted(self) -> None:
        variable = self.project.variable("tnhusscpbl_tavg-al-hxy-u", table_id="atmos")
        axes = [
            time_axis(self.project, values=[15.0], bounds=[[0.0, 30.0]]),
            hybrid_axis(self.project),
            *horizontal_axes(self.project),
        ]
        ps_entry = self.project.zfactor("ps")
        ps = cmor.ZFactor(
            name="ps",
            units="hPa",
            dimensions=ps_entry.dimensions,
            values=np.full((1, 2, 2), 1000.0),
        )
        zfactors = hybrid_zfactors(self.project)[:-1] + [ps]
        ds = self._write(
            variable, np.zeros((1, 2, 2, 2), dtype="f4"), axes, zfactors=zfactors
        )
        np.testing.assert_allclose(ds["ps"].values, 100000.0)
        self.assertEqual(ds["ps"].attrs["units"], "Pa")

    def test_writer_converts_each_chunk_and_appends(self) -> None:
        variable = self.project.variable(
            "tnhusscpbl_tavg-al-hxy-u", table_id="atmos", units="d-1"
        )
        zfactors = hybrid_zfactors(self.project)[:-1] + [
            self.project.zfactor("ps", units="hPa")
        ]
        output_path = self.tmp_path / "writer.nc"
        for existing, time_value, bounds in (
            ("error", 15.0, [0.0, 30.0]),
            ("append", 45.0, [30.0, 60.0]),
        ):
            with cmor.DatasetWriter(
                self.info,
                variable,
                [
                    time_axis(self.project),
                    hybrid_axis(self.project),
                    *horizontal_axes(self.project),
                ],
                zfactors=zfactors,
                path=output_path,
                existing=existing,
            ) as writer:
                writer.write(
                    np.full((1, 2, 2, 2), 86.4, dtype="f4"),
                    time_values=[time_value],
                    time_bounds=[bounds],
                    zfactors={"ps": np.full((1, 2, 2), 1000.0, dtype="f4")},
                )

        ds = load_dataset(output_path)
        np.testing.assert_allclose(ds["tnhusscpbl"].values, 0.001, rtol=1e-6)
        self.assertEqual(ds["tnhusscpbl"].attrs["original_units"], "d-1")
        np.testing.assert_allclose(ds["ps"].values, 100000.0)
        self.assertEqual(ds["ps"].attrs["original_units"], "hPa")
        self.assertEqual(ds.sizes["time"], 2)


if __name__ == "__main__":
    unittest.main()
