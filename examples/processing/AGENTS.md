**Parent context:** \`../AGENTS.md\`

# Processing examples

## Purpose

- Demonstrates reciprocal-space calibration, azimuthal integration, background subtraction, centering, filtering, ellipse analysis, template matching, and diffraction-vector finding.

## Key files

- `calibrating_recip_space.py` — experimental Au data, diffsims simulation, and scale/camera-length fitting.
- `azimuthal_integration.py` / `background_subtraction.py` / `filtering_data.py` — common diffraction-processing workflows.
- `template_matching.py` / `vector_finding.py` — disk templates, peak finding, markers, and subpixel refinement.
- `circular_hough_transform.py` / `determining_ellipticity.py` — geometric and ellipse-analysis workflows.

## Local patterns & rules

- `calibrating_recip_space.py` calls `au_grating_20cm(allow_download=True)` and `au_phase(allow_download=True)`; execution needs network or populated Pooch caches, diffsims, and SciPy.
- Integration examples frequently use `inplace=False` and distinguish 1D from polar 2D outputs. Preserve input signals and expected output signal types when editing them.
- `vector_finding.py` catches GUI failure only around `find_peaks(interactive=True)`; template matching, plotting, and subpixel refinement still execute afterward. Its narrative recommends upsampling around 2–4 because larger values increase compute with little improvement.
- From the repository root, `cd examples/processing && MPLBACKEND=agg python vector_finding.py` reproduces the gallery working directory for that script. A headless backend does not make every interactive path equivalent.

## Dependencies

- pyxem signals/data, HyperSpy, NumPy/SciPy, Dask, Matplotlib, diffsims, and scikit-image. Selected scripts need Pooch data or GUI support.
