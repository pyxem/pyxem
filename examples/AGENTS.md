**Parent context:** \`../AGENTS.md\`

# Sphinx-Gallery examples

## Purpose

- Contains short, executable Sphinx-Gallery scripts grouped by category. Full workflows belong in the external `pyxem-demos` tutorials rather than here.

## Key files

- `README.rst` — root gallery header and the `examples-index` label used by other documentation.
- Category `README.rst` files — subsection headers required for gallery discovery; scripts do not use a manually maintained toctree.
- Category `*.py` files — executable examples with reST module docstrings/titles, `# %%` cell separators, commented reST narrative, and optional `# sphinx_gallery_thumbnail_number = N`.

## Directory guide

- [`processing/`](processing/AGENTS.md) — calibration, integration, peak finding, and template matching.
- [`loading_data/`](loading_data/AGENTS.md) — binary/MRC loading and metadata.
- [`orientation_mapping/`](orientation_mapping/AGENTS.md) — diffsims/orix simulation and orientation workflows.
- [`plotting/`](plotting/AGENTS.md) — interactive plotting and source-tree file output.

## Local patterns & rules

- `doc/conf.py` executes paths not containing `sgskip`; no current source script contains that marker, so a clean normal build attempts every eligible script. Pytest does not separately execute these scripts—the documentation build is their integration test.
- Gallery execution uses each source script's parent as the working directory. Builds and manual runs can therefore write into `examples/`, and running from another directory can behave differently.
- Network-dependent scripts include `processing/calibrating_recip_space.py`, `vectors/glass_symmetry.py`, `standards/flat_ewalds_sphere_assumption.py`, `amorphous_characterization/FEM.py`, and `loading_data/loading_mrc_files.py`. `pyxem.data` uses the Pooch cache/`PYXEM_DATA_DIR`; the direct MRC download does not.
- Interactive/widget examples need headless validation. Some orientation, strain, and plotting examples allocate large 4D data or lazy arrays; "small example" does not necessarily mean cheap execution.
- Renaming scripts or categories changes gallery anchors, URLs, and API minigallery backreferences. Existing public misspellings such as `standards/pixel_coodinates.py` should not be renamed casually.

## Dependencies

- pyxem, HyperSpy, NumPy/Dask, Matplotlib, diffsims, and orix are common. Selected scripts also need Pooch network access, large data caches, SciPy/scikit-image, or interactive GUI backends.
