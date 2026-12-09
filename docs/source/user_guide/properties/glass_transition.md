# Glass transition

## Quantities and prerequisites

TGMD estimates a glass transition temperature in K from a change in the density–temperature relation during cooling. Start with an equilibrated model and retain the density and temperature history. Use consistent pressure, cell and force field when comparing materials.

## Workflow and standard settings

{py:class}`radonpy.sim.preset.tg.TGMD` searches available density information, prepares the high-temperature state and generates a cooling schedule. {py:meth}`radonpy.sim.preset.tg.TGMD.exec` returns the molecule and analysis results. Inspect the fit and density trace and retain the generated inputs. AutoMD `4_tg.py` passes `cooling_rate=8000`; the library default is 1000. The parameter is nominal **steps per temperature interval**, split into two stages of `int(cooling_rate/2)` steps. Convert to a rate only after accounting for the interval and the integration time step. The displayed cooling duration is approximate.

The compatibility arguments `time_step` and `eq_step` do not change the current builders' 1 fs time step or the equilibration stage's 500,000 steps. Check the generated schedule. GROMACS requires compatible thermostat and explicit barostat settings.

## Quality and backend

Fit a transition only if temperatures span both regimes and density relaxes on the chosen schedule. Cooling speed, thermal history, size and fit windows influence the result. Compare replicate cells and windows. `TGMD_Additional` and some alternative analysis modes are reserved. See [known limitations](../../known_limitations.md) and the [backend table](../backend_support.md).
