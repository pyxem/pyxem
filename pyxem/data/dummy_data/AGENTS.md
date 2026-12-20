**Parent context:** \`../AGENTS.md\`

# Dummy diffraction data

## Purpose

- Builds synthetic diffraction images, NBED-like datasets, geometric disk/ring patterns, and crystal simulations for tests and examples. Its public API is exported separately from the higher-level simulators in `pyxem/data/__init__.py`.

## Key files

- `__init__.py` — exports convenience generators, `MakeTestData`, `generate_4d_data`, `DiffractionTestImage`, `DiffractionTestDataset`, and `CrystalSTEMSimulation`.
- `make_diffraction_test_data.py` — probe-by-probe image generation, supersampling, blur, backgrounds, and navigation masks.
- `dummy_data.py` — convenience signal generators used throughout the test suite.
- `make_overlapping_nanocrystals.py` — diffsims/orix-based overlapping-crystal simulation; explicitly not optimized for speed.

## Local patterns & rules

- Axis order is API-specific: `generate_4d_data` allocates `(probe_size_y, probe_size_x, image_size_y, image_size_x)` and uses `(y, x)` per-probe parameter arrays. `DiffractionTestDataset` instead allocates `(probe_x, probe_y, detector_x, detector_y)` and expects position masks with that same `(probe_x, probe_y)` shape. Check the specific API rather than assuming one universal order.
- `lazy=True` generally wraps an already generated NumPy array with Dask or `.as_lazy()`; it does not make generation lazy or reduce peak allocation.
- Noise and random placement may use global `numpy.random`, and `CrystalSTEMSimulation` also uses stdlib `random` for amplitudes/phases. Some convenience functions instead use a local `default_rng(seed)`. Check each helper's actual RNG and seed handling rather than assuming one global seed makes output deterministic.
- Tests live outside this subtree in `pyxem/tests/dummy_data/`. Use those mirrored tests for changes and account for the memory cost of full 4D arrays and noise temporaries.

## Dependencies

- NumPy and Dask provide array storage/conversion; HyperSpy supplies signal classes. Diffsims, orix, SciPy, and scikit-image support crystal simulation and geometric operations.
