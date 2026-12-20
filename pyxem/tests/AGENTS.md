**Parent context:** \`../AGENTS.md\`

# Test suite

## Purpose

- Contains the main mirrored tests for components, dummy data, generators, libraries, signals, and utilities. Experimental data-loader tests are separate in `pyxem/data/test/`.

## Key files

- `conftest.py` — sets Matplotlib to `agg`, defines `--runslow` and the `slow` marker, and provides shared structure, diffraction, vector, and library fixtures.
- `components/`, `dummy_data/`, `generators/`, `library/`, `signals/`, `utils/` — mirrored test modules; `detectors/` has no current tests.
- `../conftest.py` — package-wide autouse cleanup and doctest namespaces.

## Local patterns & rules

- Package-level fixtures run every test in a temporary working directory, disable progress bars, and close figures. Do not use repo-relative paths. `np`, `hs`, and `pxm` are injected into doctests only, not ordinary test modules.
- Slow tests are skipped unless `--runslow` is supplied. There are no nested `conftest.py` files; additional fixtures belong in the relevant test module or class.
- Test filenames are not always one-to-one with source files: `test_expt_utils.py` tests `diffraction.py`, `test_calibration_utils.py` tests `calibration.py`, `test_correlation_utils.py` imports `_correlations.py`, and `test_signal_utils.py` tests `_signals.py`. The indexation file is currently spelled `test_rotation_tempate_match.py` (`tempate`).
- CuPy skips check import success, not CUDA-device availability. RANSAC tests skip below scikit-image 0.26, and randomness is not controlled by a global seed fixture.
- Run focused tests from the repository root, for example `pytest pyxem/tests/utils/test_dask_tools.py` or `pytest pyxem/tests/utils --runslow`. Use the root guide's `--pyargs pyxem` command for full runs so `pyxem/data/test/` is included.

## Dependencies

- Even utility-only collection imports diffpy, diffsims, HyperSpy, and pyxem signals through `conftest.py`. Indexation tests additionally use orix, Dask, Numba, and SciPy; GPU/dask extras must be installed explicitly when needed.
