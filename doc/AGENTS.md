**Parent context:** \`../AGENTS.md\`

# Documentation

## Purpose

- Contains the Sphinx user guide, external-notebook tutorial index, examples gallery configuration, API reference, developer guide, citations, and deployment assets.

## Key files

- `index.rst` / `conf.py` — top-level toctree and Sphinx, autosummary, nbsphinx, and Sphinx-Gallery configuration.
- `Makefile` / `check-demos.sh` — HTML/linkcheck build targets and external demo checkout/update script.
- `user_guide/` / `dev_guide/` / `reference/index.rst` / `tutorials/index.rst` — handwritten documentation entry points.
- `_templates/` — custom autosummary and gallery-backlink templates.
- `bibliography.bib` / `_static/` / `CNAME` — citations, logos/version switcher, and `pyxem.org` deployment.

## Directory guide

- [`user_guide/`](user_guide/AGENTS.md) — handwritten topical guides and their toctrees.
- [`dev_guide/`](dev_guide/AGENTS.md) — contributor, testing, documentation, and release instructions.
- [`_templates/`](_templates/AGENTS.md) — Jinja/autosummary customization.
- [`../examples/AGENTS.md`](../examples/AGENTS.md) — source scripts executed into the gallery.

## Local patterns & rules

- From `doc/`, use `make html` for HTML and optionally `make linkcheck`. `make demos` separately clones or pulls `pyxem-demos` into `tutorials/pyxem-demos`; it requires network, mutates that checkout, and is not a prerequisite enforced by `make html`. `make.bat` has no `demos` target.
- Do not edit `_build/`, `examples/`, `reference/generated/`, or `sg_execution_times.rst`; they are generated. Edit package docstrings, top-level `examples/`, `reference/index.rst`, or `_templates/` instead.
- Tutorial notebooks come from external `pyxem-demos` and use stored outputs (`nbsphinx_execute = "never"`). Update `tutorials/index.rst` for new numeric prefixes; unmatched globs can be hidden by warning suppression.
- `nitpicky = True`: use valid Sphinx/intersphinx references and NumPy-style docstrings. `SPHINX_GALLERY_PARALLEL` controls gallery parallelism separately from Sphinx's `--jobs`.
- The Read the Docs redirect uses `../docs_redirect/conf.py`, which is separate from this full documentation build.

## Dependencies

- Sphinx, nbsphinx, Sphinx-Gallery, autosummary, and the `doc` extra are required. CI also installs graphviz/optipng; full builds may need external demos, network downloads, and Pooch data caches.
