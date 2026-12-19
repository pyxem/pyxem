**Parent context:** \`../AGENTS.md\`

# Plotting examples

## Purpose

- Demonstrates diffraction-pattern plotting, units, lazy navigators, interactive line profiles, and faster navigation of large signals.

## Key files

- `fast_plotting_tricks.py` — navigator precomputation/replacement, slider navigation, and `.zspy` save/reload.
- `interactive_line_profile.py` — `Line2DROI`, axis events, HyperSpy interactive callbacks, and widgets.
- `plotting_a_diffraction_pattern.py` / `plotting_different_units.py` — basic plotting and unit-aware display.

## Local patterns & rules

- `fast_plotting_tricks.py` writes `fast_and_compressed.zspy` into the working directory and reloads it. Gallery execution therefore writes into this source directory; the root `.gitignore` anticipates this artifact.
- `interactive_line_profile.py` calls `simulated_strain(..., lazy=True)` with `32 × 32` navigation and `512 × 512` signal shapes. Generation still allocates roughly 2 GiB before lazy conversion.
- Interactive examples connect ROI and axes-manager events and add widgets. Validate them with an appropriate backend rather than assuming a headless build exercises the same behavior; Qt/blitting suggestions are narrative and are unavailable in some remote/Colab environments.
- Lazy navigator optimizations such as `compute_navigator()`, explicit navigators, and `navigator="slider"` address different plotting costs; preserve the distinction when editing the example.

## Dependencies

- HyperSpy plotting/interactive APIs, Matplotlib and optional GUI/widget backends, Dask, pyxem data generators, and Zarr for `.zspy` output.
