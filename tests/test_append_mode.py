from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import xarray as xr

import cmor
from dataset_helpers import (
    curvilinear_grid,
    dataset_info,
    equivalent,
    horizontal_axes,
    hybrid_axis,
    hybrid_zfactors,
    load_dataset,
    time_axis,
)
from table_helpers import cmip7_project


def shifted_horizontal_axes(project: cmor.ProjectTables) -> list[cmor.Axis]:
    return [
        project.axis(
            "latitude",
            values=[-30.0, 60.0],
            bounds=[[-75.0, 15.0], [15.0, 90.0]],
        ),
        project.axis(
            "longitude",
            values=[90.0, 270.0],
            bounds=[[0.0, 180.0], [180.0, 360.0]],
        ),
    ]


class DatasetWriterAppendModeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.project = cmip7_project()

    def test_append_compatible_data_matches_cmorize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            info = self.project.dataset_info(dataset_info(tmp_path))
            variable = self.project.variable("tos_tavg-u-hxy-sea", table_id="ocean")
            output_path = tmp_path / "writer.nc"
            existing_data = np.arange(8, dtype="f4").reshape(2, 2, 2)
            append_data = np.arange(8, 12, dtype="f4").reshape(1, 2, 2)
            full_data = np.concatenate([existing_data, append_data], axis=0)

            full_time = time_axis(
                self.project,
                values=[15.0, 45.0, 75.0],
                bounds=[[0.0, 30.0], [30.0, 60.0], [60.0, 90.0]],
            )
            expected_path = cmor.cmorize(
                info,
                variable,
                [full_time, *horizontal_axes(self.project)],
                full_data,
                path=tmp_path / "expected.nc",
            )

            with cmor.DatasetWriter(
                info,
                variable,
                [time_axis(self.project), *horizontal_axes(self.project)],
                path=output_path,
            ) as writer:
                writer.write(
                    existing_data,
                    time_values=[15.0, 45.0],
                    time_bounds=[[0.0, 30.0], [30.0, 60.0]],
                )

            with cmor.DatasetWriter(
                info,
                variable,
                [time_axis(self.project), *horizontal_axes(self.project)],
                path=output_path,
                existing="append",
            ) as writer:
                writer.write(
                    append_data,
                    time_values=[75.0],
                    time_bounds=[[60.0, 90.0]],
                )
                path = writer.close()

            self.assertEqual(path, output_path)
            actual = load_dataset(path)
            expected = load_dataset(expected_path)
            self.assertEqual(len(actual["time"]), 3)
            np.testing.assert_array_equal(actual["time"].values, [15.0, 45.0, 75.0])
            np.testing.assert_array_equal(actual["tos"].values, full_data)
            xr.testing.assert_identical(equivalent(actual), equivalent(expected))

    def test_append_with_scalar_coordinate_matches_cmorize(self) -> None:
        # tas has a scalar height coordinate (C2).
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            info = self.project.dataset_info(dataset_info(tmp_path))
            variable = self.project.variable("tas_tavg-h2m-hxy-u", table_id="atmos")
            output_path = tmp_path / "writer.nc"
            existing_data = np.arange(4, dtype="f4").reshape(1, 2, 2)
            append_data = np.arange(4, 8, dtype="f4").reshape(1, 2, 2)

            full_time = time_axis(
                self.project, values=[15.0, 45.0], bounds=[[0.0, 30.0], [30.0, 60.0]]
            )
            expected_path = cmor.cmorize(
                info,
                variable,
                [full_time, *horizontal_axes(self.project)],
                np.concatenate([existing_data, append_data], axis=0),
                path=tmp_path / "expected.nc",
            )

            for existing, data, time_values, time_bounds in (
                ("error", existing_data, [15.0], [[0.0, 30.0]]),
                ("append", append_data, [45.0], [[30.0, 60.0]]),
            ):
                with cmor.DatasetWriter(
                    info,
                    variable,
                    [time_axis(self.project), *horizontal_axes(self.project)],
                    path=output_path,
                    existing=existing,
                ) as writer:
                    writer.write(data, time_values=time_values, time_bounds=time_bounds)

            actual = load_dataset(output_path)
            expected = load_dataset(expected_path)
            self.assertEqual(actual["tas"].attrs["coordinates"], "height")
            xr.testing.assert_identical(equivalent(actual), equivalent(expected))

    def test_append_rejects_incompatible_non_time_axis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            info = self.project.dataset_info(dataset_info(tmp_path))
            variable = self.project.variable("tos_tavg-u-hxy-sea", table_id="ocean")
            output_path = tmp_path / "writer.nc"

            with cmor.DatasetWriter(
                info,
                variable,
                [time_axis(self.project), *horizontal_axes(self.project)],
                path=output_path,
            ) as writer:
                writer.write(
                    np.ones((1, 2, 2), dtype="f4"),
                    time_values=[15.0],
                    time_bounds=[[0.0, 30.0]],
                )

            writer = cmor.DatasetWriter(
                info,
                variable,
                [time_axis(self.project), *shifted_horizontal_axes(self.project)],
                path=output_path,
                existing="append",
            )
            writer.write(
                np.ones((1, 2, 2), dtype="f4"),
                time_values=[45.0],
                time_bounds=[[30.0, 60.0]],
            )

            with self.assertRaisesRegex(ValueError, "lat.*values differ"):
                writer.close()

    def test_append_rejects_non_monotonic_time_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            info = self.project.dataset_info(dataset_info(tmp_path))
            variable = self.project.variable("tos_tavg-u-hxy-sea", table_id="ocean")
            output_path = tmp_path / "writer.nc"

            with cmor.DatasetWriter(
                info,
                variable,
                [time_axis(self.project), *horizontal_axes(self.project)],
                path=output_path,
            ) as writer:
                writer.write(
                    np.ones((1, 2, 2), dtype="f4"),
                    time_values=[45.0],
                    time_bounds=[[30.0, 60.0]],
                )

            writer = cmor.DatasetWriter(
                info,
                variable,
                [time_axis(self.project), *horizontal_axes(self.project)],
                path=output_path,
                existing="append",
            )
            writer.write(
                np.ones((1, 2, 2), dtype="f4"),
                time_values=[15.0],
                time_bounds=[[0.0, 30.0]],
            )

            with self.assertRaisesRegex(ValueError, "monotonic"):
                writer.close()

    def test_append_rejects_non_contiguous_time_bounds_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            info = self.project.dataset_info(dataset_info(tmp_path))
            variable = self.project.variable("tos_tavg-u-hxy-sea", table_id="ocean")
            output_path = tmp_path / "writer.nc"

            with cmor.DatasetWriter(
                info,
                variable,
                [time_axis(self.project), *horizontal_axes(self.project)],
                path=output_path,
            ) as writer:
                writer.write(
                    np.ones((1, 2, 2), dtype="f4"),
                    time_values=[15.0],
                    time_bounds=[[0.0, 30.0]],
                )

            writer = cmor.DatasetWriter(
                info,
                variable,
                [time_axis(self.project), *horizontal_axes(self.project)],
                path=output_path,
                existing="append",
            )
            writer.write(
                np.ones((1, 2, 2), dtype="f4"),
                time_values=[75.0],
                time_bounds=[[60.0, 90.0]],
            )

            with self.assertRaisesRegex(ValueError, "contiguous"):
                writer.close()

    def test_append_requires_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            info = self.project.dataset_info(dataset_info(tmp_path))
            variable = self.project.variable("tos_tavg-u-hxy-sea", table_id="ocean")
            writer = cmor.DatasetWriter(
                info,
                variable,
                [time_axis(self.project), *horizontal_axes(self.project)],
                path=tmp_path / "missing.nc",
                existing="append",
            )
            writer.write(
                np.ones((1, 2, 2), dtype="f4"),
                time_values=[15.0],
                time_bounds=[[0.0, 30.0]],
            )

            with self.assertRaises(FileNotFoundError):
                writer.close()

    def test_append_with_2d_curvilinear_grid_mapping_matches_cmorize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            info = self.project.dataset_info(dataset_info(tmp_path))
            variable = self.project.variable("hfls_tavg-u-hxy-u", table_id="atmos")
            grid = curvilinear_grid(self.project)
            output_path = tmp_path / "writer-grid.nc"
            existing_data = np.arange(24, dtype="f4").reshape(2, 3, 4)
            append_data = np.arange(24, 36, dtype="f4").reshape(1, 3, 4)
            full_data = np.concatenate([existing_data, append_data], axis=0)
            full_time = time_axis(
                self.project,
                values=[15.0, 45.0, 75.0],
                bounds=[[0.0, 30.0], [30.0, 60.0], [60.0, 90.0]],
            )
            expected_path = cmor.cmorize(
                info,
                variable,
                [full_time],
                full_data,
                grid=grid,
                path=tmp_path / "expected-grid.nc",
            )

            with cmor.DatasetWriter(
                info,
                variable,
                [time_axis(self.project)],
                path=output_path,
                grid=grid,
            ) as writer:
                writer.write(
                    existing_data,
                    time_values=[15.0, 45.0],
                    time_bounds=[[0.0, 30.0], [30.0, 60.0]],
                )

            with cmor.DatasetWriter(
                info,
                variable,
                [time_axis(self.project)],
                path=output_path,
                grid=grid,
                existing="append",
            ) as writer:
                writer.write(
                    append_data,
                    time_values=[75.0],
                    time_bounds=[[60.0, 90.0]],
                )

            actual = load_dataset(output_path)
            expected = load_dataset(expected_path)
            xr.testing.assert_identical(equivalent(actual), equivalent(expected))
            self.assertEqual(actual["hfls"].attrs["grid_mapping"], "crs")
            np.testing.assert_array_equal(
                actual["latitude"].values,
                expected["latitude"].values,
            )
            np.testing.assert_array_equal(
                actual["vertices_longitude"].values,
                expected["vertices_longitude"].values,
            )

    def test_append_rejects_incompatible_grid_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            info = self.project.dataset_info(dataset_info(tmp_path))
            variable = self.project.variable("hfls_tavg-u-hxy-u", table_id="atmos")
            output_path = tmp_path / "writer-grid.nc"

            with cmor.DatasetWriter(
                info,
                variable,
                [time_axis(self.project)],
                path=output_path,
                grid=curvilinear_grid(self.project, mapping_latitude=90.0),
            ) as writer:
                writer.write(
                    np.ones((1, 3, 4), dtype="f4"),
                    time_values=[15.0],
                    time_bounds=[[0.0, 30.0]],
                )

            writer = cmor.DatasetWriter(
                info,
                variable,
                [time_axis(self.project)],
                path=output_path,
                grid=curvilinear_grid(self.project, mapping_latitude=80.0),
                existing="append",
            )
            writer.write(
                np.ones((1, 3, 4), dtype="f4"),
                time_values=[45.0],
                time_bounds=[[30.0, 60.0]],
            )

            with self.assertRaisesRegex(
                ValueError,
                "crs.*latitude_of_projection_origin",
            ):
                writer.close()

    def test_append_with_zfactors_matches_cmorize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            info = self.project.dataset_info(dataset_info(tmp_path))
            variable = self.project.variable(
                "tnhusscpbl_tavg-al-hxy-u",
                table_id="atmos",
            )
            output_path = tmp_path / "writer-zfactor.nc"
            axes = [
                time_axis(self.project),
                hybrid_axis(self.project),
                *horizontal_axes(self.project),
            ]
            existing_data = np.arange(8, dtype="f4").reshape(1, 2, 2, 2)
            append_data = np.arange(8, 16, dtype="f4").reshape(1, 2, 2, 2)
            full_data = np.concatenate([existing_data, append_data], axis=0)
            existing_ps = np.full((1, 2, 2), 99000.0, dtype="f4")
            append_ps = np.full((1, 2, 2), 99100.0, dtype="f4")
            full_ps = np.concatenate([existing_ps, append_ps], axis=0)
            full_time = time_axis(
                self.project,
                values=[15.0, 45.0],
                bounds=[[0.0, 30.0], [30.0, 60.0]],
            )
            expected_path = cmor.cmorize(
                info,
                variable,
                [full_time, hybrid_axis(self.project), *horizontal_axes(self.project)],
                full_data,
                zfactors=hybrid_zfactors(self.project, full_ps),
                path=tmp_path / "expected-zfactor.nc",
            )

            with cmor.DatasetWriter(
                info,
                variable,
                axes,
                path=output_path,
                zfactors=hybrid_zfactors(self.project, existing_ps),
            ) as writer:
                writer.write(
                    existing_data,
                    time_values=[15.0],
                    time_bounds=[[0.0, 30.0]],
                )

            with cmor.DatasetWriter(
                info,
                variable,
                axes,
                path=output_path,
                zfactors=hybrid_zfactors(self.project, append_ps),
                existing="append",
            ) as writer:
                writer.write(
                    append_data,
                    time_values=[45.0],
                    time_bounds=[[30.0, 60.0]],
                )

            actual = load_dataset(output_path)
            expected = load_dataset(expected_path)
            xr.testing.assert_identical(equivalent(actual), equivalent(expected))
            np.testing.assert_array_equal(actual["ps"].values, full_ps)
            self.assertIn("formula_terms", actual["lev"].attrs)

    def test_append_rejects_incompatible_zfactor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            info = self.project.dataset_info(dataset_info(tmp_path))
            variable = self.project.variable(
                "tnhusscpbl_tavg-al-hxy-u",
                table_id="atmos",
            )
            output_path = tmp_path / "writer-zfactor.nc"
            axes = [
                time_axis(self.project),
                hybrid_axis(self.project),
                *horizontal_axes(self.project),
            ]
            ps = np.full((1, 2, 2), 99000.0, dtype="f4")

            with cmor.DatasetWriter(
                info,
                variable,
                axes,
                path=output_path,
                zfactors=hybrid_zfactors(self.project, ps),
            ) as writer:
                writer.write(
                    np.ones((1, 2, 2, 2), dtype="f4"),
                    time_values=[15.0],
                    time_bounds=[[0.0, 30.0]],
                )

            writer = cmor.DatasetWriter(
                info,
                variable,
                axes,
                path=output_path,
                zfactors=hybrid_zfactors(self.project, ps, a_values=[0.8, 0.2]),
                existing="append",
            )
            writer.write(
                np.ones((1, 2, 2, 2), dtype="f4"),
                time_values=[45.0],
                time_bounds=[[30.0, 60.0]],
            )

            with self.assertRaisesRegex(ValueError, "variable 'a' values differ"):
                writer.close()

    def test_sequential_appends_accumulate_and_remain_appendable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            info = self.project.dataset_info(dataset_info(tmp_path))
            variable = self.project.variable("tos_tavg-u-hxy-sea", table_id="ocean")
            axes = [time_axis(self.project), *horizontal_axes(self.project)]
            output_path = tmp_path / "writer.nc"
            chunks = [
                np.arange(8, dtype="f4").reshape(2, 2, 2),
                np.arange(8, 12, dtype="f4").reshape(1, 2, 2),
                np.arange(12, 20, dtype="f4").reshape(2, 2, 2),
            ]

            with cmor.DatasetWriter(info, variable, axes, path=output_path) as writer:
                writer.write(
                    chunks[0],
                    time_values=[15.0, 45.0],
                    time_bounds=[[0.0, 30.0], [30.0, 60.0]],
                )

            with cmor.DatasetWriter(
                info,
                variable,
                axes,
                path=output_path,
                existing="append",
            ) as writer:
                writer.write(
                    chunks[1],
                    time_values=[75.0],
                    time_bounds=[[60.0, 90.0]],
                )
                writer.close()

            with cmor.DatasetWriter(
                info,
                variable,
                axes,
                path=output_path,
                existing="append",
            ) as writer:
                writer.write(
                    chunks[2],
                    time_values=[105.0, 135.0],
                    time_bounds=[[90.0, 120.0], [120.0, 150.0]],
                )

            actual = load_dataset(output_path)
            np.testing.assert_array_equal(
                actual["time"].values,
                [15.0, 45.0, 75.0, 105.0, 135.0],
            )
            np.testing.assert_array_equal(
                actual["tos"].values,
                np.concatenate(chunks, axis=0),
            )

    def test_append_preserves_history_and_refreshes_provenance_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            info = self.project.dataset_info(dataset_info(tmp_path))
            variable = self.project.variable("tos_tavg-u-hxy-sea", table_id="ocean")
            axes = [time_axis(self.project), *horizontal_axes(self.project)]
            output_path = tmp_path / "writer.nc"
            old_history = "original history entry"
            old_creation_date = "1900-01-01T00:00:00Z"
            old_tracking_id = "old-tracking-id"

            with cmor.DatasetWriter(info, variable, axes, path=output_path) as writer:
                writer.write(
                    np.ones((1, 2, 2), dtype="f4"),
                    time_values=[15.0],
                    time_bounds=[[0.0, 30.0]],
                )

            with xr.open_dataset(
                output_path,
                decode_times=False,
                mask_and_scale=False,
            ) as opened:
                rewritten = opened.load()
            rewritten.attrs.update({
                "history": old_history,
                "creation_date": old_creation_date,
                "tracking_id": old_tracking_id,
            })
            rewritten.to_netcdf(output_path)
            rewritten.close()

            with cmor.DatasetWriter(
                info,
                variable,
                axes,
                path=output_path,
                existing="append",
            ) as writer:
                writer.write(
                    np.ones((1, 2, 2), dtype="f4"),
                    time_values=[45.0],
                    time_bounds=[[30.0, 60.0]],
                )

            actual = load_dataset(output_path)
            self.assertEqual(actual.attrs["history"], old_history)
            self.assertNotEqual(actual.attrs["creation_date"], old_creation_date)
            self.assertNotEqual(actual.attrs["tracking_id"], old_tracking_id)

    def test_append_reports_specific_attribute_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            info = self.project.dataset_info(dataset_info(tmp_path))
            variable = self.project.variable("tos_tavg-u-hxy-sea", table_id="ocean")
            axes = [time_axis(self.project), *horizontal_axes(self.project)]
            output_path = tmp_path / "writer.nc"

            with cmor.DatasetWriter(
                info,
                variable,
                axes,
                path=output_path,
                attrs={"append_marker": "existing"},
            ) as writer:
                writer.write(
                    np.ones((1, 2, 2), dtype="f4"),
                    time_values=[15.0],
                    time_bounds=[[0.0, 30.0]],
                )

            writer = cmor.DatasetWriter(
                info,
                variable,
                axes,
                path=output_path,
                attrs={"append_marker": "new"},
                existing="append",
            )
            writer.write(
                np.ones((1, 2, 2), dtype="f4"),
                time_values=[45.0],
                time_bounds=[[30.0, 60.0]],
            )

            with self.assertRaisesRegex(
                ValueError,
                "global attribute 'append_marker' differs.*existing.*new",
            ):
                writer.close()

    def test_append_with_edge_format_time_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            info = self.project.dataset_info(dataset_info(tmp_path))
            variable = self.project.variable("tos_tavg-u-hxy-sea", table_id="ocean")
            axes = [time_axis(self.project), *horizontal_axes(self.project)]
            output_path = tmp_path / "writer.nc"

            with cmor.DatasetWriter(info, variable, axes, path=output_path) as writer:
                writer.write(
                    np.ones((2, 2, 2), dtype="f4"),
                    time_values=[15.0, 45.0],
                    time_bounds=[0.0, 30.0, 60.0],
                )

            with cmor.DatasetWriter(
                info,
                variable,
                axes,
                path=output_path,
                existing="append",
            ) as writer:
                writer.write(
                    np.ones((1, 2, 2), dtype="f4"),
                    time_values=[75.0],
                    time_bounds=[60.0, 90.0],
                )

            actual = load_dataset(output_path)
            np.testing.assert_array_equal(
                actual["time_bnds"].values,
                [[0.0, 30.0], [30.0, 60.0], [60.0, 90.0]],
            )

    def test_append_preserves_original_on_validation_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            info = self.project.dataset_info(dataset_info(tmp_path))
            variable = self.project.variable("tos_tavg-u-hxy-sea", table_id="ocean")
            output_path = tmp_path / "writer.nc"

            with cmor.DatasetWriter(
                info,
                variable,
                [time_axis(self.project), *horizontal_axes(self.project)],
                path=output_path,
            ) as writer:
                writer.write(
                    np.ones((1, 2, 2), dtype="f4"),
                    time_values=[15.0],
                    time_bounds=[[0.0, 30.0]],
                )

            writer = cmor.DatasetWriter(
                info,
                variable,
                [time_axis(self.project), *shifted_horizontal_axes(self.project)],
                path=output_path,
                existing="append",
            )
            writer.write(
                np.ones((1, 2, 2), dtype="f4") * 2.0,
                time_values=[45.0],
                time_bounds=[[30.0, 60.0]],
            )
            with self.assertRaises(ValueError):
                writer.close()

            with xr.open_dataset(output_path, decode_times=False) as unchanged:
                self.assertEqual(len(unchanged["time"]), 1)
                np.testing.assert_array_equal(unchanged["time"].values, [15.0])


if __name__ == "__main__":
    unittest.main()
