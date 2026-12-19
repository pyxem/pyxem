**Parent context:** \`../AGENTS.md\`

# Data-loading examples

## Purpose

- Demonstrates binary/MRC loading, lazy chunk selection, slicing, and explicit manipulation of scales and calibration metadata.

## Key files

- `loading_mrc_files.py` — direct Zenodo retrieval/extraction followed by eager and lazy HyperSpy MRC loads.
- `setting_scales_and_metadata.py` — navigation/signal axes, detector gain, beam energy, pixel size, center, and convergence-angle metadata.
- `README.rst` — gallery subsection header.

## Local patterns & rules

- `loading_mrc_files.py` retrieves `ZrNbMrc.zip` into `os.getcwd()` and extracts it there with `extractall`; it bypasses `PYXEM_DATA_DIR`. Artifact location depends on the invocation directory, and later loads use relative `ZrNbMrc/...mrc` paths.
- The MRC example uses `lazy=True` and example chunks `(10, 10, -1, -1)`. Lazy loading does not make every operation cheap: unrestricted `.sum()` can load the full dataset, while the shown sliced sum computes only the slice.
- `setting_scales_and_metadata.py` calls `simulated_strain(..., lazy=True)` with `32 × 32` navigation and `512 × 512` signal shapes. Generation still allocates roughly 2 GiB before lazy conversion; do not treat this as a lightweight metadata example.
- Axis scales/units/names/offsets are set through `axes_manager`; detector and microscope metadata use the signal's `calibration` object. Zip/extracted MRC artifacts are ignored by the root `.gitignore` and should not be committed.

## Dependencies

- Pooch, HyperSpy/RosettaSciIO MRC readers, Dask, and pyxem simulated data. The MRC script requires network access on a cold cache and writes download/extraction artifacts.
