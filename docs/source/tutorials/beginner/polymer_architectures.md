# Polymer architectures and tacticity

Compare PE, PS and PMMA homopolymers with alternating, random and block PE/PS chains. The repeat units are `*CC*`, `*CC(c1ccccc1)*` and `*CC(C)(C(=O)OC)*`; methyl terminal groups derive from `*C`.

Scientific mode implements the documented research path. Full-length production calculations and quantitative scientific validation have not been performed. Reference results are not yet available.

<!-- status-start -->
| Smoke status | Tested environment | Tested scope |
| --- | --- | --- |
| chains (PS): PASS | WSL2 Ubuntu 26.04.1, Python 3.14.7, RadonPy 1.0b2 | chains: Capped PE, PS, PMMA and all three copolymer sequences; residue and atom checks |

Smoke validation: chains (PS): execution=PASS, science=NOT_APPLICABLE, reference=NOT_AVAILABLE.

Scientific validation: chains (PS): execution=NOT_RUN, science=NOT_APPLICABLE, reference=NOT_AVAILABLE.
<!-- status-end -->

## Prerequisites and downloads

Install [RadonPy and the required environment](../../installation.md) on Linux or WSL2. The default material is PS (`*CC(c1ccccc1)*`). Confirm the mode and backend and work from a fresh directory. Keep these files together.

- {download}`Python script <../../../examples/tutorials/polymer_architectures.py>`
- {download}`Jupyter Notebook <../../../examples/tutorials/polymer_architectures.ipynb>`
- {download}`tutorial_common.py <../../../examples/tutorials/tutorial_common.py>`
- {download}`materials.json <../../../examples/tutorials/materials.json>`
- {download}`tutorial_status.json <../../../examples/tutorials/tutorial_status.json>`

## Run the tutorial

1. Start with the plan. Confirm the mode, stage and required upstream artifacts.
2. Begin with `--tacticity atactic`. Try `isotactic` or `syndiotactic` for the chiral PS and PMMA cases. PE has no tacticity to report. The alternating `n` counts cycles through the two units, the random `n` is the target total, and the block list gives each block length. Compare the requested mixture with the residue counts in `composition.json`.
3. Inspect `run_manifest.json`, the named local analysis files and scope before passing the run to another tutorial.

```bash
python polymer_architectures.py --material PS --mode smoke --dry-run
python polymer_architectures.py --material PS --mode smoke
python polymer_architectures.py --material PS --mode scientific --dry-run
```

| Mode | Settings and intended result |
| --- | --- |
| Smoke | `chains` builds capped oligomers, validates atom counts, linkers and connectivity, and writes JSON and a 2D view. |
| Scientific | `chains` targets roughly 1,000 explicit atoms per homopolymer and derives a matching copolymer scale. GAFF2_mod and Gasteiger are intentional here. Use RESP templates from S01 for simulation-ready research runs through S02. |

Set `--mode scientific` explicitly to run the research workflow after reviewing the plan, selecting the stage and supplying any required upstream run. Refer to the [run and artifact workflow](../workflow.md) for hashes, output roles and safe restart.

## Interpret the output

Failure to pack or connect a chain calls for checking the linker labels, repeat sequence and tacticity. Increasing a retry budget is not evidence of a correct structure.

Continue with the [User Guide](../../user_guide/polymer_construction.md), {py:func}`radonpy.core.poly.polymerize_rw` or the [tutorial catalog](../index.md).

## Script

```{literalinclude} ../../../examples/tutorials/polymer_architectures.py
:language: python
```
