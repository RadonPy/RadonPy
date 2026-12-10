# AutoMD research protocol

Use the [batch tutorial](../tutorials/applications/automated_workflows.md) to inspect an executable plan before explicitly launching the original stages.

AutoMD joins separate calculations through saved files and metadata. Run each stage in the correct project directory with a unique identifier. Start from the research settings below and adapt them to the polymer, the property and available backend.

```text
0_qm  →  1_eq  →  2_rst_eq when more equilibration is needed
                   │
                   └→ 3_tc / 4_tg / 5_sp / 6_ef_dp when eligible
```

| Stage | Baseline calculation |
| --- | --- |
| `0_qm.py` · geometry | Conformer search with GAFF2_mod MM and `wb97m-d3bj` optimization at `6-31G(d,p)`. Use the saved conformer for later properties. |
| `0_qm.py` · charges and electronic response | RESP defaults to HF/6-31G(d), with element-specific basis overrides. Single-point and static polarizability use `wb97m-d3bj` at `6-311G(d,p)` and `6-311+G(2d,p)` respectively, with their own basis overrides. TD-DFT is off by default and uses `cam-b3lyp-d3bj` with 486, 589 and 656 nm when enabled. |
| `0_qm.py` · termini | `*C` / `CH3` by default. `RadonPy_Do_Ter` defaults to false. Keep the matching terminal template when using supplied or existing termini. By default a single terminal template fills both ends; a distinct second template is supported. |
| `1_eq.py` · chain and packing | GAFF2_mod, target 1,000 atoms **per chain**, 10 chains, initial density 0.05 g/cm³ and atactic placement where applicable. DP is calculated from target atom count and terminal groups. For copolymers the realized sequence changes the count. |
| `1_eq.py` · equilibrium | Defaults to 300 K, 1 atm and EQ21step (0.8 g/cm³ setup target, 600 K maximum temperature, 50,000 atm pressure scale, 1 fs, 5 million-step sampling). [Stage schedule](equilibration.md) |
| `2_rst_eq.py` | Reuse prior output and add equilibration when needed. `RadonPy_RetryEQ` defaults to 0 in the first script and 2 in the restart script. The latter converts an explicit 0 to 2. |
| `3_tc.py` | Müller–Plathe NEMD with decomposition, 5,000,000 integration steps at 0.2 fs plus 500,000 decomposition steps. The analyzer starts at sample index 4,000 by default. |
| `4_tg.py` | TGMD with `cooling_rate=8000` versus library default `1000` nominal steps per temperature interval. |
| `5_sp.py` | `Rerun`, with a current script resource choice of 16 MPI ranks. The default analysis starts at record 2,000. LAMMPS requires TALLY; GROMACS has a separate rerun path. |
| `6_ef_dp.py` | Alternating field at 10 GHz along z, ten waves, amplitude tuning and NPT. Frequency is supplied in Hz; field magnitude is in V/Å. |

## Inputs and workflow controls

Set `RadonPy_DBID` for a unique work directory and quote `RadonPy_SMILES` so the shell preserves attachment symbols. QM and packing scripts read `RadonPy_Monomer_ID` and terminal settings such as `RadonPy_SMILES_TER` and `RadonPy_TER_ID`. The first stage can prepare QM scratch via `RadonPy_TMP_Dir`; store permanent outputs separately. Set `RadonPy_OMP`, `RadonPy_MPI` and `RadonPy_GPU` to match the executable and resources. QM uses separate settings including `RadonPy_OMP_Psi4` and `RadonPy_MEM_Psi4`. Review the supplied shell scripts for site-specific setup and paths before using them. Flags such as `RadonPy_Do_TDDFT` are tested against the literal string `True` in the scripts.

The EQ and restart scripts and the Tg script read `RadonPy_MD_Solver`, `RadonPy_Interaction_Profile` and `RadonPy_Barostat`. The SP script reads the solver and interaction profile. The TC and default dielectric scripts use LAMMPS-specific workflows. For GROMACS, use the [backend guide](gromacs.md) to choose model and workflow settings.

## Gates and outputs

`check_eq` screens the production run. The EQ scripts set `do_TC` from that result and set it to false when the computed nematic order is at least 0.1. This is an AutoMD rule for these workflows. The TC script skips when `do_TC` is false and records `check_tc` from the temperature-gradient diagnostic. Tg, SP and dielectric scripts check `check_eq` before proceeding. A skipped stage may exit with code zero. Verify the flags and outputs. Force overrides can run stages that failed screening, so record them explicitly if used for diagnosis.

Keep the input metadata and `analyze/results.csv` with the monomer templates, JSON/pickle snapshots, logs and engine-specific trajectory and restart files. Some runs keep separate directories for stage analysis. Follow [reproducibility](reproducibility.md) for recording the run and the [property chapters](properties/index.md) for analysis settings. Temperature, pressure, size and analysis windows should be justified for the material.
