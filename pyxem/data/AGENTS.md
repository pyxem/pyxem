**Parent context:** \`../AGENTS.md\`

# Data loaders and simulated datasets

## Purpose

- Provides in-memory simulated/dummy datasets and Pooch-backed experimental dataset loaders. This is primarily generator and loader code, not a directory of bundled experimental arrays.

## Key files

- `__init__.py` — public simulator and loader exports, plus the doctest-skip policy for downloaded datasets.
- `_data.py` — `Dataset` and the module-level Pooch `kipper` instance implementing cache lookup, hash checks, and downloads.
- `_registry.py` — authoritative dataset hashes and URLs.
- `simulated_*.py` — Si/Fe, strain, overlap, tilt, and DPC data generators.
- [`dummy_data/`](dummy_data/AGENTS.md) — lower-level synthetic diffraction images, datasets, and crystal simulation.

## Local patterns & rules

- Experimental loaders default to `allow_download=False`; missing files raise `ValueError`, while `True` permits download. Cache files are MD5-checked. `PYXEM_DATA_DIR` overrides the Pooch cache root when `_data.py` is imported, and versioned cache directories are not cleaned automatically.
- Adding a downloaded dataset requires coordinated updates to `_registry.py`, `_data.py`, `__init__.py` (imports, `__all__`, and doctest policy), and tests. Placing a payload beside `_data.py` does not currently make `fetch_file_path()` use it.
- Tests are split between `pyxem/data/test/` and `pyxem/tests/dummy_data/`. The active `test_load_au_grating` test may download and retry; large-download siblings are hard-skipped. Default `simulated_strain()` also allocates about 2 GiB before optional lazy conversion, so deselect its test for lighter data-focused runs.
- `si_grains` and `fe_multi_phase_grains` use `seed` for navigator placement through a local `default_rng`; their random orientations are generated separately with orix random APIs. The seed alone therefore does not make all output deterministic.
- CI excludes `pyxem/data/` from its doctest command. Several Sphinx-Gallery examples download datasets, so documentation builds can require network access and large caches.

## Dependencies

- Pooch and HyperSpy handle retrieval/loading; Zarr (`<3`) is imported by `.zspy` loaders. Simulations heavily use diffsims, orix, diffpy, NumPy, Dask, SciPy, and scikit-image.
