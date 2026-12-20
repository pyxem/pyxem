**Parent context:** \`../AGENTS.md\`

# User guide

## Purpose

- Contains handwritten topical documentation for installation, loading data, Jupyter, distributed data, GPU computation, citations, open datasets, and related projects.

## Key files

- `index.rst` — grouped toctrees for getting started, usage, and resources; includes `intro.rst`.
- `installing.rst` / `loading_data.rst` / `using_a_jupyter_notebook.rst` — onboarding workflows.
- `distributed_big_data.rst` / `gpu_computations.rst` — optional Dask and CuPy workflows.
- `bibliography.rst` / `cite.rst` / `open_datasets_workflows.rst` / `related_projects.rst` — resource pages.

## Local patterns & rules

- Register new pages in the appropriate `index.rst` toctree. The usage section links to `../tutorials/index.rst`, `../examples/index.rst`, and `../reference/index.rst`; preserve those relative paths and labels.
- Keep installation and optional-compute instructions synchronized with `setup.py`: `tests`, `dev`, `doc`, `gpu`, and `dask` are separate extras.
- Use valid Sphinx/intersphinx references under the parent guide's `nitpicky = True` setting. Citations use the parent `bibliography.bib` and Sphinx citation roles.

## Dependencies

- reST, Sphinx, intersphinx, and the bibliography extension. Dask/GPU pages describe optional dependencies that are not installed by the `tests` or `dev` extras.
