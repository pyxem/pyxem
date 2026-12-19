**Parent context:** \`../AGENTS.md\`

# Orientation-mapping examples

## Purpose

- Demonstrates single-phase, multi-phase, and on-zone orientation mapping using simulated Si/Fe data, polar diffraction, diffsims simulations, and orix rotations.

## Key files

- `single_phase_orientation.py` — Si grains/phase, reduced-fundamental rotation sampling, and `get_orientation`.
- `multi_phase_orientation.py` — BCC/FCC simulation, correlation heatmaps, and crystal-map conversion.
- `on_zone_orientation.py` — tilt-boundary data with explicit `Rotation.from_euler` simulations.

## Local patterns & rules

- The shared workflow creates a polar signal, simulates diffraction over rotation space with `with_direct_beam=False`, applies gamma correction, calls `get_orientation`, and plots the result. Increasing `npt_azim` improves sampling but increases compute.
- `multi_phase_orientation.py` uses `n_best=-1` with `frac_keep=1`, returning all simulated orientations and explicitly warning about memory spikes. Do not copy those settings into constrained tests or builds without reducing the workload.
- These scripts use simulated data rather than explicit `allow_download=True` calls; their main cost is data generation, diffraction simulation, and orientation matching.
- Method/function references and the `pyxemorientationmapping2022` citation must remain valid under the documentation's nitpicky and bibliography settings.

## Dependencies

- pyxem data/signals, diffsims `SimulationGenerator`, orix rotations/sampling/vectors, HyperSpy, NumPy, and Dask. Expect significant CPU and memory use.
