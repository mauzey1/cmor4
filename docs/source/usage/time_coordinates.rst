Time Coordinates
================

Set ``calendar`` and ``frequency`` on the time axis. From these, CMOR:

* checks that the calendar is valid and that the time values are spaced as
  the frequency requires;
* writes the calendar on the time coordinate;
* sets the dataset's ``frequency`` attribute.

If you set ``frequency``, it must match the variable table. If you leave it
out, CMOR uses the table's frequency. The CMIP7 tables do not define a
frequency, so with CMIP7 you must set ``frequency`` on the time axis.
Fixed fields, such as land area, have no time axis.

Calendars and bounds
--------------------

Set the calendar that your source data uses. Give time values and bounds
in the axis's ``units``. Continuing from the :doc:`basic_usage` example
(which defines ``project``), this code creates a monthly time axis on a
``noleap`` calendar:

.. code-block:: python

   time_axis = project.axis(
       "time", calendar="noleap", frequency="mon",
       values=[15.5, 45.0, 74.5],
       bounds=[[0.0, 31.0], [31.0, 59.0], [59.0, 90.0]],
       units="days since 1850-01-01",
   )

Pass ``calendar`` as an argument to the axis, as above. Putting it in the
axis's ``attrs`` raises an error when the axis is created. Putting it in
the dataset metadata raises an error when the file is written. A project's CV
can still require other calendar-related global attributes; see
:doc:`controlled_vocabularies`.

Time units
----------

Give time units as ``<unit> since <date>``, as in the example above.
When CMOR writes them:

* the words up to ``since`` are written in lowercase, and spaces and tabs
  are trimmed from the ends and reduced to one space between words, so
  ``"Days  Since 1850-01-01"`` is written as ``"days since 1850-01-01"``.
  The reference date and any time after it are kept as given;
* when the coordinate table sets the unit, as the ``days since ?`` entries
  in the bundled tables do, the values and bounds are converted to that
  unit and the reference date is kept, as CMOR3 does. Values in
  ``"hours since 1850-01-01"`` are written in ``"days since 1850-01-01"``.

The conversion uses the axis calendar. Seconds, minutes, hours, and days
can be converted in any calendar, and ``months since`` only in the
``360_day`` calendar. Units that cannot be converted, such as ``months
since`` in the ``noleap`` calendar, raise ``AxisValidationError`` when the
axis is created. Give the values in days instead.

Values passed to ``DatasetWriter.write()`` are in the units the time axis
was created with, and are converted the same way.

Axes created without project tables, such as the :class:`~cmor.Axis`
objects in the forecast example below, keep their unit; only the case and
spacing are cleaned.

The case and spacing of the ``parent_time_units`` dataset attribute are
cleaned in the same way.

Forecast reference time
-----------------------

Forecast data has a *reference time*: the time the forecast started. When
you include a reference-time axis, CMOR adds a ``leadtime`` coordinate equal
to ``time - reference time``. This short example builds the axes and
variable directly, without project tables, to keep the focus on time:

.. code-block:: python

   import cmor
   import numpy as np

   time = cmor.Axis(
       name="time", standard_name="time", axis="T",
       values=[0.0, 6.0, 12.0], units="hours since 2020-01-01",
       calendar="standard", frequency="6hr",
   )
   reference_time = cmor.Axis(
       name="reftime1", out_name="reftime",
       standard_name="forecast_reference_time", scalar=True,
       values=[0.0], units="hours since 2020-01-01",
   )
   variable = cmor.Variable(
       name="tas", dimensions=("time",), units="K",
   )
   path = cmor.cmorize(
       cmor.DatasetInfo(), variable, [time, reference_time],
       np.full(3, 280.0), path="./output/forecast.nc",
   )
   print(path)

The output file has a ``leadtime`` coordinate with values ``[0, 6, 12]``
in hours. ``DatasetWriter`` also adds ``leadtime`` when you write in pieces;
see :doc:`incremental_writing`.
