**Parent context:** \`../AGENTS.md\`

# Model components

## Purpose

- Provides HyperSpy 1D fitting components for reduced-intensity/PDF analysis: Lobato and International Tables atomic-scattering models plus a polynomial multiple-scattering correction.

## Key files

- `scattering_fit_component_lobato.py` — `ScatteringFitComponentLobato`.
- `scattering_fit_component_xtables.py` — `ScatteringFitComponentXTables`.
- `reduced_intensity_correction_component.py` — `ReducedIntensityCorrectionComponent`.
- `__init__.py` and `../hyperspy_extension.yaml` — public re-exports and `components1D` registration; update both when adding or renaming components.

## Local patterns & rules

- Classes subclass `hyperspy.component.Component` and implement `function(x)`. Scattering components cache diffsims parameter tables and use HyperSpy's private `_whitelist` for `elements`/`fracs` serialization; these paths are upgrade-sensitive.
- Scattering `function(x)` implementations expect a NumPy-like array with `.size` and set `self.square_sum` for later normalization. `ReducedIntensityCorrectionComponent.function()` instead evaluates a polynomial from `self.a` through `self.d`.
- `ReducedIntensityCorrectionComponent.__init__` accepts `a`, `b`, `c`, and `d` but does not forward those values to `Component.__init__`. Do not assume constructor arguments initialize the parameters; add direct coverage when working on it.
- Tests are in `pyxem/tests/components/`, but scattering tests are mainly initialization/fit smoke tests. Reduced-intensity correction currently has indirect coverage in `pyxem/tests/signals/test_reduced_intensity1d.py`.

## Dependencies

- HyperSpy, NumPy, and diffsims scattering-parameter tables. Internal consumers include `pyxem/signals/reduced_intensity1d.py` and `pyxem/generators/red_intensity_generator1d.py`.
