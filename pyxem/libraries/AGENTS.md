**Parent context:** \`../AGENTS.md\`

# Calibration library

## Purpose

- Currently contains only `CalibrationDataLibrary`, a legacy container for Au X-grating and MoO3 diffraction patterns/images and their plotting. It is not a current structure or diffraction-vector library despite broader historical docstrings.

## Key files

- `calibration_library.py` — `CalibrationDataLibrary` and its plotting dispatch.
- `__init__.py` — re-exports `CalibrationDataLibrary`; import it with `from pyxem.libraries import CalibrationDataLibrary` because `pyxem.__init__` does not import this subpackage.

## Local patterns & rules

- The class subclasses `dict` but stores calibration objects as attributes rather than mapping entries. Do not infer normal mapping behavior from the base class.
- `plot_calibration_data()` dispatches on four exact string keys, calls `data.plot()`, and optionally attaches an ROI to signal axes.
- The constructor is decorated deprecated since 0.18.0 with removal 0.20.0 but remains in 0.21.0. Treat this as overdue legacy code, not a home for new APIs without an explicit design decision; current calibration lives in `pyxem/utils/calibration.py`.
- Tests are under singular `pyxem/tests/library/`, not `tests/libraries/`, with additional legacy use in `pyxem/tests/generators/test_calibration_generator.py`.

## Dependencies

- The module itself imports only the internal deprecation helper; callers supply HyperSpy signals and ROIs.
