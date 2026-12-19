**Parent context:** \`../AGENTS.md\`

# Sphinx templates

## Purpose

- Customizes Jinja/autosummary output for modules, classes, functions, attributes, and methods, including Sphinx-Gallery `minigallery` backlinks.

## Key files

- `custom-module-template.rst` — recursive module autosummary and selection of class/function templates.
- `custom-class-template.rst` — attribute/method blocks and class-level gallery backlinks.
- `custom-function-template.rst` / `custom-attribute-template.rst` / `custrom-method-template.rst` — object-specific directives and backlinks.
- `autosummary/base.rst` — minimal base autosummary template.

## Local patterns & rules

- `../reference/index.rst` selects `custom-module-template.rst` and generates into `reference/generated/`; edit these sources, never generated pages.
- Preserve Jinja blocks, loop filtering, and whitespace control when changing templates. `minigallery` backlinks depend on Sphinx-Gallery metadata, so validate with a gallery-enabled documentation build.
- `custom-class-template.rst` currently references `custom-method-template.rst`, but the existing file is misspelled `custrom-method-template.rst`. Handle this mismatch deliberately rather than assuming either name is correct; check template resolution and generated output before renaming.

## Dependencies

- Jinja, Sphinx autosummary/autodoc, and Sphinx-Gallery. Package docstrings and top-level `examples/` supply the content rendered through these templates.
