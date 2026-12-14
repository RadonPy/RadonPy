# Thermal conductivity and heat-flux decomposition

Measure directional heat transport in a PE cell prepared by S02. Compare reverse NEMD, Langevin hot/cold regions and equilibrium Green–Kubo heat-flux integrals.

Scientific mode implements the documented research path. Full-length production calculations and quantitative scientific validation have not been performed. Reference results are not yet available.

<!-- status-start -->
| Smoke status | Tested environment | Tested scope |
| --- | --- | --- |
| mp (PE): PARTIAL; decomposition (PE): PARTIAL; langevin (PE): PARTIAL; gk (PE): PARTIAL | WSL2 Ubuntu 26.04.1, Python 3.14.7, RadonPy 1.0b2 | mp: Final thermo block and finite temperature slabs from a 2,000-step reverse NEMD run; decomposition: Final two thermo blocks with shared boundary, temperature slabs and both native decomposition files; langevin: Final hot/cold NEMD block, finite native flux traces and temperature slabs; gk: 2,000-step CPU Green–Kubo with switched 8–12 Å interactions, finite conductivity and autocorrelation profiles |

Smoke validation: mp (PE): execution=PARTIAL, science=NOT_RUN, reference=NOT_AVAILABLE; decomposition (PE): execution=PARTIAL, science=NOT_RUN, reference=NOT_AVAILABLE; langevin (PE): execution=PARTIAL, science=NOT_RUN, reference=NOT_AVAILABLE; gk (PE): execution=PARTIAL, science=NOT_RUN, reference=NOT_AVAILABLE.

Scientific validation: mp (PE): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE; decomposition (PE): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE; langevin (PE): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE; gk (PE): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE.
<!-- status-end -->

## Prerequisites and downloads

Install [RadonPy and the required environment](../../installation.md) on Linux or WSL2. The default material is PE (`*CC*`). Confirm the mode and backend and work from a fresh directory. Keep these files together.

- {download}`Python script <../../../examples/tutorials/thermal_conductivity.py>`
- {download}`Jupyter Notebook <../../../examples/tutorials/thermal_conductivity.ipynb>`
- {download}`tutorial_common.py <../../../examples/tutorials/tutorial_common.py>`
- {download}`materials.json <../../../examples/tutorials/materials.json>`
- {download}`tutorial_status.json <../../../examples/tutorials/tutorial_status.json>`
- {download}`equilibration.py <../../../examples/tutorials/equilibration.py>`

## Run the tutorial

1. Start with the plan. Confirm the mode, stage and required upstream artifacts.
2. Generate `equilibration.py --material PE` in the matching mode, and pass `--input-run <S02-run>`. Select `--axis x`, `y` or `z`. Check temperature slabs, stationary heat flux, gradient fit (`Tgrad_check`, `Qgrad_r2`) and repeat the calculation on independent cells. Heat flux is W/m², gradient K/m and conductivity W/(m K). Integrated flux traces are in J/m².
3. Inspect `run_manifest.json`, the named local analysis files and scope before passing the run to another tutorial.

```bash
python thermal_conductivity.py --material PE --mode smoke --dry-run
python thermal_conductivity.py --material PE --mode smoke --input-run /path/to/upstream-run
python thermal_conductivity.py --material PE --mode scientific --dry-run
```

| Mode | Settings and intended result |
| --- | --- |
| Smoke | `mp`, `langevin` and `gk` use short windows to check actual native signals. `decomposition` is a separate path. Short runs cannot establish a stable gradient or converged correlation integral. |
| Scientific | AutoMD uses five million 0.2 fs steps with `--stage decomposition` and 500,000 additional decomposition steps (`rep=3`, `rep_other=1`). Rotate the axis only with matching replicated cell and slab geometry. Langevin uses hot/cold reservoirs; GK uses native kappa/correlation outputs. Set `--analysis-init` as a record index. |

Set `--mode scientific` explicitly to run the research workflow after reviewing the plan, selecting the stage and supplying any required upstream run. Refer to the [run and artifact workflow](../workflow.md) for hashes, output roles and safe restart.

## Interpret the output

**Green–Kubo electrostatics.** The centroid stress compute requires finite-range electrostatics. The tested CPU path uses `lj/charmm/coul/charmm`, with 8 Å and 12 Å switching cutoffs for LJ and Coulomb interactions and no KSpace solver. The preset disables INTEL acceleration and uses the CPU fallback when KOKKOS would be selected. An earlier short PE run produced finite conductivity and autocorrelation profiles. Cutoff sensitivity and correlation convergence still require quantitative validation.

**Reverse NEMD gradient acceptance.** `Tgrad_check` evaluates the linearity of the time-averaged temperature profile. `Tgrad_rate` describes the fraction of individual temperature profile blocks satisfying the linearity criterion and is provided for diagnostic purposes only. A low `Tgrad_rate` does not necessarily indicate an invalid conductivity estimate, particularly for highly conductive materials with small temperature gradients.

Inspect the convergence of the averaged gradient and heat flux before interpreting the calculated conductivity.

For fit diagnostics, non-decomposed MP and Langevin use the final thermo block. Decomposition selects the final production and decomposition blocks in order, including their shared boundary record. The full trace shows both blocks. The Scientific fit selects the positional `--analysis-init` (default 4000) and optional exclusive `--analysis-last` on both thermo and temperature profiles. Component decomposition reads its two full native flux profiles separately.

NEMD retains long-range PPPM. Decomposition may require CPU fallback and compatible centroid stress computes. `--intermolecular` is an explicit CPU TALLY-dependent variant. Review the post-fix NEMD validation scope and scientific status before interpreting results.

Continue with the [User Guide](../../user_guide/properties/thermal_conductivity.md), {py:class}`radonpy.sim.preset.tc.NEMD_MP` or the [tutorial catalog](../index.md).

## Script

```{literalinclude} ../../../examples/tutorials/thermal_conductivity.py
:language: python
```
