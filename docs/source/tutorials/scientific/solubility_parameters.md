# Solubility parameters

Replay a PS trajectory with the original topology and frame volumes to calculate cohesive energy density (CED) and Hildebrand components.

Scientific mode implements the documented research path. Full-length production calculations and quantitative scientific validation have not been performed. Reference results are not yet available.

<!-- status-start -->
| Smoke status | Tested environment | Tested scope |
| --- | --- | --- |
| rerun (PS): FAIL | WSL2 Ubuntu 26.04.1, Python 3.14.7, RadonPy 1.0b2 | rerun: Native LAMMPS replay completed; analysis rejected its invalid components |

Smoke validation: rerun (PS): execution=FAIL, science=NOT_RUN, reference=NOT_AVAILABLE.

Scientific validation: rerun (PS): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE.
<!-- status-end -->

## Prerequisites and downloads

Install [RadonPy and the required environment](../../installation.md) on Linux or WSL2. The default material is PS (`*CC(c1ccccc1)*`). Confirm the mode and backend and work from a fresh directory. Keep these files together.

- {download}`Python script <../../../examples/tutorials/solubility_parameters.py>`
- {download}`Jupyter Notebook <../../../examples/tutorials/solubility_parameters.ipynb>`
- {download}`tutorial_common.py <../../../examples/tutorials/tutorial_common.py>`
- {download}`materials.json <../../../examples/tutorials/materials.json>`
- {download}`tutorial_status.json <../../../examples/tutorials/tutorial_status.json>`
- {download}`equilibration.py <../../../examples/tutorials/equilibration.py>`

## Run the tutorial

1. Start with the plan. Confirm the mode, stage and required upstream artifacts.
2. Run `equilibration.py --material PS` in the matching mode. Pass `--input-run <S02-run>`. Select `--analysis-init` and optional exclusive `--analysis-last` after checking the saved record count. A molecule JSON by itself is insufficient.
3. Inspect `run_manifest.json`, the named local analysis files and scope before passing the run to another tutorial.

```bash
python solubility_parameters.py --material PS --mode smoke --dry-run
python solubility_parameters.py --material PS --mode smoke --input-run /path/to/upstream-run
python solubility_parameters.py --material PS --mode scientific --dry-run
```

| Mode | Settings and intended result |
| --- | --- |
| Smoke | `rerun` uses the short NPT trajectory and a record window starting at zero. The diagnostic must have actual rerun frames and finite results. |
| Scientific | `rerun` follows the AutoMD data flow with default start record 2000; its usual five-million-step input schedule is distinct from the frame range actually analyzed. The wrapper uses TALLY on LAMMPS and estimates intramolecular energies for up to the first 31 molecules while keeping the entire molecule count for normalization. |

Set `--mode scientific` explicitly to run the research workflow after reviewing the plan, selecting the stage and supplying any required upstream run. Refer to the [run and artifact workflow](../workflow.md) for hashes, output roles and safe restart.

## Interpret the output

**Observed limitation.** The short PS native rerun completed and produced nonfinite electrostatic SP components, so the full component analysis remains FAIL. Inspect the native output and analysis window. See [Known limitations](../../known_limitations.md) for the cross-backend scope.

Inspect ordering, box volumes and the representativeness of the sample in mixed systems. Negative components or invalid input can produce NaN or an error. CED is J/cm³ and SP components are MPa½.

Continue with the [User Guide](../../user_guide/properties/solubility_parameters.md), {py:class}`radonpy.sim.preset.sp.Rerun` or the [tutorial catalog](../index.md).

## Script

```{literalinclude} ../../../examples/tutorials/solubility_parameters.py
:language: python
```
