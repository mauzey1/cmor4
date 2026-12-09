"""Convert data values to the units the project tables require.

The tables decide which units are written; :mod:`cmor._table_common` decides
whether a user's units can be converted. This module only converts values and
describes the conversion in the file's ``history``.
"""

from __future__ import annotations

from typing import Any

import cf_units
import numpy as np

_DEFAULT_TOLERANCE = 1.0e-6


def valid_value_mask(
    values: np.ma.MaskedArray,
    missing_value: Any = None,
    tolerance: float = _DEFAULT_TOLERANCE,
) -> np.ndarray:
    """Return a boolean mask of the entries that are neither masked nor missing.

    An entry is missing when it is within *tolerance* (relative) of
    *missing_value*.
    """

    valid = ~np.ma.getmaskarray(values)
    if missing_value is not None:
        try:
            valid &= ~np.isclose(
                values.filled(np.nan),
                float(missing_value),
                rtol=float(tolerance),
                atol=0.0,
                equal_nan=False,
            )
        except (TypeError, ValueError):
            pass
    return valid


def convert_values(
    values: Any,
    source: str,
    target: str,
    *,
    missing_value: Any = None,
    tolerance: float = _DEFAULT_TOLERANCE,
) -> Any:
    """Return *values* converted from *source* units to *target* units.

    Masked entries and entries equal to *missing_value* are left unchanged.
    Floating-point values keep their type; other numbers become ``float64``.
    Lists and scalars are returned as lists and scalars, NumPy and masked
    arrays as arrays of the same kind, and dask arrays stay lazy.
    """

    if hasattr(values, "__dask_graph__"):
        return values.map_blocks(
            convert_values,
            source,
            target,
            missing_value=missing_value,
            tolerance=tolerance,
            dtype=_converted_dtype(values.dtype),
        )
    masked = np.ma.asarray(values)
    result = masked.astype(_converted_dtype(masked.dtype))
    data = np.ma.getdata(result)
    valid = valid_value_mask(masked, missing_value, tolerance)
    data[valid] = cf_units.Unit(source).convert(data[valid], cf_units.Unit(target))
    if np.ma.isMaskedArray(values):
        return result
    if isinstance(values, np.ndarray):
        return data
    return data.item() if data.shape == () else data.tolist()


def _converted_dtype(dtype: np.dtype) -> np.dtype:
    return dtype if dtype.kind == "f" else np.dtype("float64")


def conversion_history(model: Any, timestamp: str | None) -> str | None:
    """Return the ``history`` note for a conversion CMOR made, or ``None``.

    The text follows CMOR3: ``"<timestamp> altered by CMOR: Converted units
    from 'degC' to 'K'."``.
    """

    original = getattr(model, "original_units", None)
    units = getattr(model, "units", None)
    if not original or not units or original == units:
        return None
    prefix = f"{timestamp} " if timestamp else ""
    return f"{prefix}altered by CMOR: Converted units from {original!r} to {units!r}."
