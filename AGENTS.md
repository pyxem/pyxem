# pyxem

## Overview

- pyxem is a Python >=3.9 library for multidimensional diffraction microscopy and 4D-STEM analysis. It is a HyperSpy extension built with diffsims, orix, Dask, NumPy, and Numba.
- This is a legacy setuptools library, not a dev-server application. Use an editable install and import it as `pyxem` (commonly `import pyxem as pxm`); HyperSpy discovers it through the entry point in `setup.py`.

## Directory guide

- [`pyxem/`](pyxem/AGENTS.md) — package modules and tests, with links to component-level guides.
- [`doc/`](doc/AGENTS.md) — Sphinx documentation sources and build configuration.
- [`examples/`](examples/AGENTS.md) — Sphinx-Gallery scripts and data-loading workflows.

## Layout and conventions

- pyxem is a HyperSpy extension registered through `setup.py`. Signal implementations live in `pyxem/signals/`; check `pyxem/hyperspy_extension.yaml` (HyperSpy registration) and `pyxem/signals/__init__.py` (public re-exports) when adding or renaming signals.
- Add notable changes to the root `CHANGELOG.rst` under `Unreleased`; `doc/changelog.rst` only includes that root file.
- Use Black and NumPy-style docstrings. Keep standard-library, third-party, and pyxem imports in three blank-line-separated blocks. The deprecation helpers are `deprecated` and `deprecated_argument` in `pyxem/utils/_deprecated.py`.

## Install and format

- This is a legacy setuptools project (`setup.py`/`setup.cfg`), with separate, non-cumulative extras. For code and tests, run `python -m pip install -e '.[tests,dev]'`; add `doc` to the extras for documentation. The `dev` extra only adds Black and pre-commit—it does not include test or doc dependencies.
- Format Python with `black pyxem` or `pre-commit run --all-files`; the shared commit-msg hook rejects AI co-author trailers. See `AI-POLICY.md` for attribution requirements.
- Do not casually relax the `numpy < 2.5` or `zarr < 3` pins in `setup.py`; their comments document compatibility constraints.

## Tests

- Run a focused test with `pytest pyxem/tests/path/to/test_file.py::TestClass::test_method`. Add `--runslow` for tests marked `slow`; otherwise they are skipped.
- The CI test command is:
  ```bash
  pytest --cov=pyxem --runslow --pyargs pyxem --durations=50 --timeout=360
  ```
  CI also sets `MPLBACKEND=agg`.
- Use `--pyargs pyxem` for full runs, not only `pytest pyxem/tests`: data tests also live in `pyxem/data/test/`. The root `pytest.ini` takes precedence over `setup.cfg`'s `[tool:pytest]`; its `testpaths` and `xfail_strict` settings are therefore not active.
- The full suite includes `pyxem/data/test/test_data.py::TestLoadData::test_load_au_grating`, which calls `au_grating(allow_download=True)` and may download from Zenodo, with retries for throttling. To omit it, append `--deselect=pyxem/data/test/test_data.py::TestLoadData::test_load_au_grating`. Downloaded datasets use the pooch cache; `PYXEM_DATA_DIR` overrides its location.
- An autouse fixture in `pyxem/conftest.py` runs each test in a temporary working directory, disables progress bars, and closes figures. Do not rely on repo-relative paths inside tests. Doctests receive `np`, `hs`, and `pxm` in their namespace from this file.
- CI's doctest command is below; the workflow marks this step `continue-on-error` and excludes data doctests:
  ```bash
  pytest --doctest-modules --doctest-continue-on-failure --ignore-glob=pyxem/tests --ignore-glob=pyxem/data pyxem
  ```

## Documentation and releases

- Install the `doc` extra for documentation. CI also installs system `graphviz` and `optipng`. From `doc/`, `make demos` clones or pulls the external `pyxem-demos` repository into `doc/tutorials/pyxem-demos` (network and git mutation), then `make html` builds the docs.
- Sphinx-Gallery executes most scripts from the top-level `examples/` directory; its `sgskip` patterns opt out. Notebooks are not executed. Do not edit generated `doc/examples/` or `doc/reference/generated/`; change their sources instead.
- `doc/conf.py` intentionally sets `NUMBA_DISABLE_JIT=1` and defaults the gallery to serial locally to avoid Dask/Numba threading crashes.
- For releases, follow `RELEASE.rst`; the version lives in `pyxem/release_info.py`. The PyPI workflow triggers on a published GitHub release or manual dispatch, not on a tag push alone.

## AI-assisted contributions

- Follow `AI-POLICY.md`. Every AI-assisted commit carries `Assisted-by: <tool>:<model>` and must not carry an AI `Co-authored-by:` trailer.
- Disable automatic co-author injection and declare AI assistance in the pull-request template.
