# Glass transition temperature

Cool a prepared PMMA cell (`*CC(C)(C(=O)OC)*`) and fit the temperature–density relation. Record both regimes, fit bounds and cooling history.

Scientific mode implements the documented research path. Full-length production calculations and quantitative scientific validation have not been performed. Reference results are not yet available.

<!-- status-start -->
| Smoke status | Tested environment | Tested scope |
| --- | --- | --- |
| tg (PMMA): PARTIAL | WSL2 Ubuntu 26.04.1, Python 3.14.7, RadonPy 1.0b2 | tg: Actual low-level cooling trace from relaxed PMMA with finite densities |

Smoke validation: tg (PMMA): execution=PARTIAL, science=NOT_RUN, reference=NOT_AVAILABLE.

Scientific validation: tg (PMMA): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE.
<!-- status-end -->

## Prerequisites and downloads

Install [RadonPy and the required environment](../../installation.md) on Linux or WSL2. The default material is PMMA (`*CC(C)(C(=O)OC)*`). Confirm the mode and backend and work from a fresh directory. Keep these files together.

- {download}`Python script <../../../examples/tutorials/glass_transition.py>`
- {download}`Jupyter Notebook <../../../examples/tutorials/glass_transition.ipynb>`
- {download}`tutorial_common.py <../../../examples/tutorials/tutorial_common.py>`
- {download}`materials.json <../../../examples/tutorials/materials.json>`
- {download}`tutorial_status.json <../../../examples/tutorials/tutorial_status.json>`
- {download}`equilibration.py <../../../examples/tutorials/equilibration.py>`

## Run the tutorial

1. Start with the plan. Confirm the mode, stage and required upstream artifacts.
2. For production use `equilibration.py --material PMMA --mode scientific --input-run <S01-run>` then pass the eligible S02 run. Inspect `cooling.csv`, the plotted trace and `tg_fit.json`. Compare temperature windows and independent cooling histories before interpreting a fitted intersection.
3. Inspect `run_manifest.json`, the named local analysis files and scope before passing the run to another tutorial.

```bash
python glass_transition.py --material PMMA --mode smoke --dry-run
python glass_transition.py --material PMMA --mode smoke --input-run /path/to/PMMA-S02-run
python glass_transition.py --material PMMA --mode scientific --dry-run
```

| Mode | Settings and intended result |
| --- | --- |
| Smoke | `tg` exercises a reduced step-wise schedule over 300–320 K, with 100 nominal steps per interval. No Tg fit is reported for Smoke. |
| Scientific | `tg` uses the TGMD density search, fixed 500,000-step equilibration and 1 fs timestep, then 200 K minimum temperature and 10 K intervals. `cooling_rate=8000` is nominal steps per interval, split into two integer half stages, rather than a rate in K/ns. The high end is determined by density search. |

Set `--mode scientific` explicitly to run the research workflow after reviewing the plan, selecting the stage and supplying any required upstream run. Refer to the [run and artifact workflow](../workflow.md) for hashes, output roles and safe restart.

## Interpret the output

The intended PMMA range samples both sides of a transition candidate; the fit may fail or require adjusted bounds. Reserved quench, continuous and TGMD_Additional paths are outside the tutorial.

Continue with the [User Guide](../../user_guide/properties/glass_transition.md), {py:class}`radonpy.sim.preset.tg.TGMD` or the [tutorial catalog](../index.md).

## Script

```{literalinclude} ../../../examples/tutorials/glass_transition.py
:language: python
```
