**Parent context:** \`../AGENTS.md\`

# pyxem package

## Purpose

- Contains the importable pyxem library, its HyperSpy extension registration, shared fixtures, implementation modules, and most tests.

## Key files

- `__init__.py` — imports the main public subpackages and defines `CUPY_INSTALLED` and version metadata.
- `hyperspy_extension.yaml` — registers signal classes and components with HyperSpy; `setup.py` supplies the single extension entry point.
- `release_info.py` — authoritative package version and release metadata, read by `setup.py`.
- `common.py` / `conftest.py` — shared definitions and package-wide test/doctest fixtures.

## Directory guide

- [`components/`](components/AGENTS.md) — HyperSpy model components.
- [`data/`](data/AGENTS.md) — simulated data and experimental dataset loaders.
- [`generators/`](generators/AGENTS.md) — processing and analysis generators.
- [`libraries/`](libraries/AGENTS.md) — calibration libraries.
- [`signals/`](signals/AGENTS.md) — HyperSpy signal implementations.
- [`tests/`](tests/AGENTS.md) — main mirrored test suite and shared fixtures.
- [`utils/`](utils/AGENTS.md) — numerical, plotting, I/O, and compatibility helpers.

## Local patterns & rules

- `__init__.py` imports several subpackages eagerly. Check circular imports when changing package-level exports or import order; some modules deliberately use function-local imports.
- `detectors/` was removed in 0.20.0; the directory now contains only stale bytecode, and old ignore entries remain in `pytest.ini`/`setup.cfg`. Do not treat those entries as a live detector API.
- The autouse fixtures in `conftest.py` apply throughout the package, including `data/test/`: tests run in a temporary working directory, progress bars are disabled, figures are closed, and doctests receive `np`, `hs`, and `pxm`.
- Keep implementation changes synchronized with their mirrored tests and the root `CHANGELOG.rst` when the change is notable.

## Dependencies

- HyperSpy and the extension YAML are central. Major subpackages also rely on diffsims, orix, Dask, NumPy/Numba, and optional CuPy; see the localized guides for module-specific requirements.
