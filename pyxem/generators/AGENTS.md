**Parent context:** \`../AGENTS.md\`

# Analysis generators

## Purpose

- Provides high-level, often legacy workflow wrappers for calibration, indexation, integration/refinement, virtual images, variance, reduced intensity/PDF, and displacement-gradient/strain maps. Newer equivalents often live in `pyxem/signals/` or `pyxem/utils/`.

## Key files

- `__init__.py` — public imports and `__all__`; keep both synchronized when changing exports.
- `indexation_generator.py` — template, accelerated, profile, and vector indexation workflows.
- `displacement_gradient_tensor_generator.py` — displacement-gradient and strain-map generation.
- `calibration_generator.py`, `subpixelrefinement_generator.py`, `virtual_image_generator.py` — important legacy workflows with newer signal-method alternatives.

## Local patterns & rules

- Check deprecation status before extending a generator. `CalibrationGenerator` points toward `Diffraction2D.calibration`; `SubpixelrefinementGenerator` toward `DiffractionVectors.subpixel_refine`. Variance, PDF, and virtual-image generators also carry removal deprecations, while old indexation classes remain as exported stubs whose constructors raise `ValueError`.
- Do not copy deprecation messages blindly: some replacements are stale or misspelled. Verify the current API and use `pyxem/utils/_deprecated.py` for new deprecations.
- HyperSpy `.map()` calls commonly use `inplace=False`, `ragged=True`, explicit output shape/dtype, `set_signal_type()`, and axis-transfer helpers. Preserve metadata and HyperSpy `(x, y)` versus NumPy row/column conventions.
- `pyxem.__init__` eagerly imports this package, and `pyxem/signals/diffraction_vectors.py` imports the displacement generator inside a method with a TODO to move it into a utility module. Avoid introducing new import-time cycles.
- Tests mirror this directory in `pyxem/tests/generators/`. Accelerated indexation is slow and skipped on macOS; several integration/subpixel tests are hard-skipped for compatibility reasons. Displacement changes may also require strain-map, segments, and virtual-dark-field signal tests.

## Dependencies

- HyperSpy, NumPy/SciPy, scikit-image, Matplotlib, lmfit, transforms3d, and diffsims. Indexation additionally uses Dask, Numba, orix, psutil, diffpy, and optional CuPy through `pyxem/utils/indexation_utils.py`.
