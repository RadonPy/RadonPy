# Deformation and oriented structures

Apply uniaxial deformation to a prepared PE cell. Observe strain, box direction and a normal stress–length contrast through relaxation.

Scientific mode implements the documented research path. Full-length production calculations and quantitative scientific validation have not been performed. Reference results are not yet available.

<!-- status-start -->
| Smoke status | Tested environment | Tested scope |
| --- | --- | --- |
| deform (PE): PARTIAL; follow-up (PE): PARTIAL | WSL2 Ubuntu 26.04.1, Python 3.14.7, RadonPy 1.0b2 | deform: Actual short heating, deformation and cooling; positive realized strain; follow-up: Short directional field trace of relaxed oriented PE |

Smoke validation: deform (PE): execution=PARTIAL, science=NOT_RUN, reference=NOT_AVAILABLE; follow-up (PE): execution=PARTIAL, science=NOT_RUN, reference=NOT_AVAILABLE.

Scientific validation: deform (PE): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE; follow-up (PE): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE.
<!-- status-end -->

## Prerequisites and downloads

Install [RadonPy and the required environment](../../installation.md) on Linux or WSL2. The default material is PE (`*CC*`). Confirm the mode and backend and work from a fresh directory. Keep these files together.

- {download}`Python script <../../../examples/tutorials/oriented_structures.py>`
- {download}`Jupyter Notebook <../../../examples/tutorials/oriented_structures.ipynb>`
- {download}`tutorial_common.py <../../../examples/tutorials/tutorial_common.py>`
- {download}`materials.json <../../../examples/tutorials/materials.json>`
- {download}`tutorial_status.json <../../../examples/tutorials/tutorial_status.json>`
- {download}`equilibration.py <../../../examples/tutorials/equilibration.py>`

## Run the tutorial

1. Start with the plan. Confirm the mode, stage and required upstream artifacts.
2. Generate `equilibration.py --material PE` in the matching mode, then run `--stage deform --input-run <S02-run> --axis x`. Run `--stage follow-up --input-run <S08-deform-run>` on the relaxed state. Lateral axes alone are pressure controlled in deformation and coordinates remap with the cell.
3. Inspect `run_manifest.json`, the named local analysis files and scope before passing the run to another tutorial.

```bash
python oriented_structures.py --material PE --mode smoke --dry-run
python oriented_structures.py --material PE --mode smoke --input-run /path/to/upstream-run
python oriented_structures.py --material PE --mode scientific --dry-run
```

| Mode | Settings and intended result |
| --- | --- |
| Smoke | `deform` uses a brief heating, a 200-step strain stage, brief cooling and relaxation. Follow-up uses a short field trace. Neither is a product-level mechanical property. |
| Scientific | `deform` uses the current preset baseline (1 fs, 5e-6 strain/fs, 100,000 deformation steps, 500,000 relaxation steps) and saves realized engineering strain. This protocol is separate from AutoMD stages 0–6. Follow-up uses the matching axis and a stated field frequency. |

Set `--mode scientific` explicitly to run the research workflow after reviewing the plan, selecting the stage and supplying any required upstream run. Refer to the [run and artifact workflow](../workflow.md) for hashes, output roles and safe restart.

## Interpret the output

Compare actual strain and response across directions and preserve native coordinate and thermo files. Development tensile presets are experimental; GROMACS lower-level deformation restrictions are separate.

Continue with the [User Guide](../../user_guide/properties/oriented_structures.md), {py:class}`radonpy.sim.preset.elong.Deformation` or the [tutorial catalog](../index.md).

## Script

```{literalinclude} ../../../examples/tutorials/oriented_structures.py
:language: python
```
