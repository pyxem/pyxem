**Parent context:** \`../AGENTS.md\`

# Utility kernels and adapters

## Purpose

- Contains numerical diffraction/image-processing kernels and HyperSpy adapters used by signal classes and generators; it is not the home of the signal classes themselves.

## Key files

- `__init__.py` — selective public re-exports; this is not an audit of which APIs are current or deprecated.
- `calibration.py` / `diffraction.py` — calibration, detector geometry, frame processing, centering, masking, and template matching.
- `vectors.py` / `indexation_utils.py` / `polar_transform_utils.py` — vector geometry, rotations, ragged vectors, indexation, and polar transforms.
- `_dask.py` / `_azimuthal_integrations.py` / `cuda_utils.py` — internal Dask chunking, Numba/CUDA kernels, and NumPy/CuPy dispatch.
- `ransac_ellipse_tools.py` / `plotting.py` — ellipse fitting and plotting helpers.
- `_deprecated.py` — `deprecated`, `deprecated_argument`, and `extend_docs` helpers.

## Local patterns & rules

- Many functions process one NumPy/SciPy/scikit-image frame and are lifted over navigation dimensions with HyperSpy `.map()`. Preserve explicit `output_signal_size`, `output_dtype`, `ragged`, and `inplace` behavior; ragged paths use object arrays.
- Coordinate order is a common failure point: helpers convert between NumPy `(y, x)` and API `(x, y)`, `_dask.py` reverses shifts/chunk-slice order, and polar output is shaped `(theta, r)`. Check axis order in focused tests.
- Underscore modules are internal. Non-underscore names are not necessarily current APIs: `calibration_utils.py`, `expt_utils.py`, `vector_utils.py`, `plotting_utils.py`, and `correlation_utils.py` are import-time `FutureWarning` compatibility shims. Check reverse imports before removing modules marked with deletion TODOs.
- `_dask.py` wraps eager data with navigation chunking and unchunked signal dimensions, while reusing lazy signal data. Some indexation helpers compute at the outer boundary and return dictionaries rather than lazy results.
- Utility changes can require updates in both `pyxem/tests/utils/` and signal/generator tests. Several test filenames are historical rather than one-to-one with source modules; see `pyxem/tests/AGENTS.md`.

## Dependencies

- NumPy, SciPy, scikit-image, scikit-learn, HyperSpy, Dask, Numba, Matplotlib, diffsims/diffpy, orix, transforms3d, pint, and psutil are used here. The separate `gpu` and `dask` extras are not included by `tests` or `dev`.
- RANSAC functionality and its tests require scikit-image >=0.26 despite the older package lower bound. Sphinx intentionally disables Numba JIT to avoid Dask/Numba threading crashes.
