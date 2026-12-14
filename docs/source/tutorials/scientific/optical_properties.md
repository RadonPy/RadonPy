# Optical properties and dispersion

Keep molecular response calculations separate from equilibrium density. PMMA QM geometry comes from S01, and a matching production density comes from S02 or G01.

Scientific mode implements the documented research path. Full-length production calculations and quantitative scientific validation have not been performed. Reference results are not yet available.

<!-- status-start -->
| Smoke status | Tested environment | Tested scope |
| --- | --- | --- |
| index (PMMA): PARTIAL; static (PE): PASS; single-point (PE): PASS; sos (PE): PASS; abbe (PE): PASS | WSL2 Ubuntu 26.04.1, Python 3.14.7, RadonPy 1.0b2 | index: Independent process with Psi4 unavailable and RadonPy QM imports blocked; equality with calc.refractive_index; static: Psi4 HF/STO-3G static PE calculation, repeat-unit mass and Lorentz–Lorenz with illustrative density; single-point: Actual HF/STO-3G electronic-propagation smoke on the PE geometry; sos: Psi4 returned all five requested TD-DFT states and finite PE indices at 486/589/656 nm; abbe: Psi4 returned five states. Three finite indices and independent Abbe arithmetic agree |

Smoke validation: index (PMMA): execution=PARTIAL, science=NOT_RUN, reference=NOT_AVAILABLE; static (PE): execution=PASS, science=NOT_RUN, reference=NOT_AVAILABLE; single-point (PE): execution=PASS, science=NOT_RUN, reference=NOT_AVAILABLE; sos (PE): execution=PASS, science=NOT_RUN, reference=NOT_AVAILABLE; abbe (PE): execution=PASS, science=NOT_RUN, reference=NOT_AVAILABLE.

Scientific validation: index (PMMA): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE; static (PMMA): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE; single-point (PMMA): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE; sos (PMMA): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE; abbe (PMMA): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE.
<!-- status-end -->

## Prerequisites and downloads

Install [RadonPy and the required environment](../../installation.md) on Linux or WSL2. The default material is PMMA (`*CC(C)(C(=O)OC)*`). Confirm the mode and backend and work from a fresh directory. Keep these files together.

- {download}`Python script <../../../examples/tutorials/optical_properties.py>`
- {download}`Jupyter Notebook <../../../examples/tutorials/optical_properties.ipynb>`
- {download}`tutorial_common.py <../../../examples/tutorials/tutorial_common.py>`
- {download}`materials.json <../../../examples/tutorials/materials.json>`
- {download}`tutorial_status.json <../../../examples/tutorials/tutorial_status.json>`
- {download}`equilibration.py <../../../examples/tutorials/equilibration.py>`

## Run the tutorial

1. Start with the plan. Confirm the mode, stage and required upstream artifacts.
2. Use `--stage static --input-run <S01-run>` for molecular response, then `--stage index --input-run <S06-static-run> --density-run <equilibrated-run>` for reuse. For `--stage sos` or `--stage abbe`, use the S01 geometry and density run. `--stage single-point` reports the electronic properties on the same geometry.
3. Inspect `run_manifest.json`, the named local analysis files and scope before passing the run to another tutorial.

```bash
python optical_properties.py --material PMMA --mode smoke --dry-run --stage static
python optical_properties.py --material PMMA --mode smoke --density 1 --polarizability 10 --molar-mass 100
python optical_properties.py --material PMMA --mode scientific --dry-run --stage static
```

| Mode | Settings and intended result |
| --- | --- |
| Smoke | `index` requires explicit diagnostic `--density`, `--polarizability` and `--molar-mass`. For example, `--density 1 --polarizability 10 --molar-mass 100` exercises the equation only. For PE SOS and Abbe smoke, S01 supplies the RESP geometry. Use diagnostic density 0.8 g/cm³ to reproduce the recorded test. The plan requests five states explicitly, and the manifest reports how many Psi4 returned. These diagnostics are separate from the production PMMA calculation. |
| Scientific | Use optimized geometry with `opt=False`, wb97m-d3bj/6-311G(d,p) for single point and 6-311+G(2d,p) for static polarization. Optional SOS/Abbe uses cam-b3lyp-d3bj, 486/589/656 nm and `p_state=0.003`. AutoMD TD-DFT is off by default. SOS static `None` and integer wavelength keys differ; CC2 requires an implementation beyond the assumed Psi4 setup. |

Set `--mode scientific` explicitly to run the research workflow after reviewing the plan, selecting the stage and supplying any required upstream run. Refer to the [run and artifact workflow](../workflow.md) for hashes, output roles and safe restart.

## Interpret the output

The index stage uses `calc.refractive_index` directly and requires no Psi4 settings. Smoke takes three explicit positive diagnostic inputs. Static QM saves the repeat molar mass in g/mol from `calc.molecular_weight`, excluding the isotope-tagged linker hydrogens. Scientific index consumes the same-source S06/static response and S02/G01 equilibrium-qualified density, with the density checked against the saved production analysis. Wavelength-resolved SOS and Abbe results have distinct fields.

Check polarizability in Å³, molar mass in g/mol, density in g/cm³ and consistent material IDs. Close to resonances or a small Abbe denominator, treat numerical stability as an open scientific question.

Continue with the [User Guide](../../user_guide/properties/optical.md), {py:func}`radonpy.sim.qm.refractive_index_sos` or the [tutorial catalog](../index.md).

## Script

```{literalinclude} ../../../examples/tutorials/optical_properties.py
:language: python
```
