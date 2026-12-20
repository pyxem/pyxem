**Parent context:** \`../AGENTS.md\`

# Signal implementations

## Purpose

- Implements pyxem's HyperSpy signal classes for diffraction, 4D-STEM, vectors, indexation, strain, in-situ data, and derived signals. Numerical kernels often live in `pyxem/utils/`; tests mirror these modules in `pyxem/tests/signals/`.

## Key files

- `common_diffraction.py` — shared ROI, virtual-image, unit, GPU-transfer, and blockwise Dask behavior.
- `diffraction1d.py` / `diffraction2d.py` — core eager and lazy diffraction hierarchies and processing methods.
- `diffraction_vectors.py`, `diffraction_vectors1d.py`, `diffraction_vectors2d.py` — single vectors, fixed-size maps, and ragged vector maps with specialized metadata.
- `electron_diffraction1d.py` / `electron_diffraction2d.py` — TEM metadata, calibration, wavelength, and diffsims integration.
- `indexation_results.py` / `insitu_diffraction2d.py` — orientation results and five-dimensional in-situ processing.

## Local patterns & rules

- Preserve the existing eager/lazy multiple-inheritance order. `as_lazy()` and `compute()` depend on HyperSpy subclass assignment; test result class, `_lazy`, axes, metadata, and chunking as well as numerical values.
- Ragged vectors use object arrays and specialized handling. Some spatial operations require unchunked signal axes; do not assume arbitrary Dask chunks are valid.
- When adding or renaming a signal, verify its class attributes, `pyxem/hyperspy_extension.yaml`, and `pyxem/signals/__init__.py`. Registration does not imply package-level export. Check import order for circular imports.
- Root `pytest.ini` excludes `common_diffraction.py`, `diffraction2d.py`, and `indexation_results.py` from normal collection, including doctests; do not assume examples in those files run.
- `differential_phase_contrast.py` is deprecated legacy functionality; use `beam_shift.py` (`BeamShift`) as the current DPC model.

## Dependencies

- HyperSpy (including compatibility-sensitive private APIs), Dask, NumPy/SciPy, diffsims, and orix are central. Numba, optional CuPy, and optional `dask-image` acceleration is mainly reached through `pyxem/utils/`; corresponding utility tests may also need updates.
