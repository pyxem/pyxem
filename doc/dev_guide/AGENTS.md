**Parent context:** \`../AGENTS.md\`

# Developer guide

## Purpose

- Contains contributor onboarding, AI-assistance rules, coding style, testing, documentation, deprecation, and release-process documentation.

## Key files

- `contributing.rst` — installation, AI assistance, style, tests, docs, deprecations, CI, and release instructions.
- `index.rst` / `intro.rst` — developer-guide toctree and introduction.

## Local patterns & rules

- Treat executable sources as authoritative when this guide ages: `setup.py` for extras/dependencies, `pyxem/utils/_deprecated.py` for deprecation helpers, `RELEASE.rst` for releases, and current GitHub workflows for CI/publishing.
- Keep AI-assistance guidance synchronized with the root `AI-POLICY.md`, pull-request template, pre-commit configuration, and compliance workflow.
- Update this guide alongside changes to developer commands or process requirements; do not copy its older commands into new automation without checking the root `AGENTS.md` and configuration files.

## Dependencies

- reST/Sphinx for rendering and links into the user guide, API reference, changelog, and external contributor resources.
