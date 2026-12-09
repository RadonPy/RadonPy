# Force-field descriptors

Generate aligned force-field features from PE, PS and PMMA. The samples use GAFF2_mod and Gasteiger for local feature engineering.

Scientific mode implements the documented research path. Full-length production calculations and quantitative scientific validation have not been performed. Reference results are not yet available.

<!-- status-start -->
| Smoke status | Tested environment | Tested scope |
| --- | --- | --- |
| descriptors (PE): PASS | WSL2 Ubuntu 26.04.1, Python 3.14.7, RadonPy 1.0b2 | descriptors: Actual parameter extraction and feature computation for PE/PS/PMMA, weights and Step boundary |

Smoke validation: descriptors (PE): execution=PASS, science=NOT_APPLICABLE, reference=NOT_AVAILABLE.

Scientific validation: descriptors (PE): execution=NOT_RUN, science=NOT_APPLICABLE, reference=NOT_AVAILABLE.
<!-- status-end -->

## Prerequisites and downloads

Install [RadonPy and the required environment](../../installation.md) on Linux or WSL2. The default material is PE (`*CC*`). Confirm the mode and backend and work from a fresh directory. Keep these files together.

- {download}`Python script <../../../examples/tutorials/forcefield_descriptors.py>`
- {download}`Jupyter Notebook <../../../examples/tutorials/forcefield_descriptors.ipynb>`
- {download}`tutorial_common.py <../../../examples/tutorials/tutorial_common.py>`
- {download}`materials.json <../../../examples/tutorials/materials.json>`
- {download}`tutorial_status.json <../../../examples/tutorials/tutorial_status.json>`

## Run the tutorial

1. Start with the plan. Confirm the mode, stage and required upstream artifacts.
2. Compare `summary.csv`, `step_kernel.csv` and `parameter_counts.csv`. `get_param_list` uses unscaled attached parameters and `get_param_mp` uses scaled cyclic oligomers with NaN padding. `--ignore-h` and `--no-polar` change selection and channel count; record the settings with feature names.
3. Inspect `run_manifest.json`, the named local analysis files and scope before passing the run to another tutorial.

```bash
python forcefield_descriptors.py --material PE --mode smoke --dry-run
python forcefield_descriptors.py --material PE --mode smoke
python forcefield_descriptors.py --material PE --mode scientific --dry-run
```

| Mode | Settings and intended result |
| --- | --- |
| Smoke | `descriptors` uses one spawned worker, cyclic length 4 and eight centers. Actual parameter samples, named features and the Step boundary are checked. |
| Scientific | `descriptors` uses cyclic length 10, 20 centers and research-size linear chains. Include mixture weights 1:3 for the PE/PS summary. Match feature order and normalization between materials and deployments. |

Set `--mode scientific` explicitly to run the research workflow after reviewing the plan, selecting the stage and supplying any required upstream run. Refer to the [run and artifact workflow](../workflow.md) for hashes, output roles and safe restart.

## Interpret the output

The Step interval is `-sigma < x-xm <= sigma`. Distinguish padded slots, undefined moments on constant features and failed SMILES. This example does not train a model or assess prediction accuracy.

Continue with the [User Guide](../../user_guide/polymer_informatics.md), {py:class}`radonpy.ff.descriptor.FF_descriptor` or the [tutorial catalog](../index.md).

## Script

```{literalinclude} ../../../examples/tutorials/forcefield_descriptors.py
:language: python
```
