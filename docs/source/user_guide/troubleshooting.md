# Troubleshooting

| Symptom | What to check and do |
| --- | --- |
| Wrong RadonPy import | Print `radonpy.__file__` and `radonpy.__version__` from outside the checkout. Use the active interpreter's `python -m pip`. |
| Engine cannot start | Run the selected executable directly, under the same shell and account. Check version, PATH and MPI runtime. Set `LAMMPS_EXEC` before import and use `GROMACS_EXEC` or `solver_path` to select a binary. |
| Accelerator unavailable | Start with a one-thread CPU run. Match requested GPU counts and MPI to the binary. Inspect the build features and KOKKOS/GPU settings. Leave package checks on. |
| Psi4 import works but a method fails | Run the short HF check and then verify method, basis, dispersion and RESP dependencies. Check memory in MB, scratch and thread count. |
| SMILES or charge/force-field assignment fails | Check attachment points, terminal templates, explicit hydrogens, stereochemistry and element support. Stop when assignment fails or charges are non-finite. Earlier RadonPy versions could encounter an RDKit stereochemistry import-order dependency. A fresh RDKit process may require an explicit import of `rdkit.Chem.EnumerateStereoisomers` for RadonPy 1.0b2's linker checks, as the structure example demonstrates. The current development version (after 1.0b2.post1) explicitly imports the required submodule. |
| Cell packing fails or box is too short | Inspect each chain geometry, reduce initial density or increase the model dimensions. For GROMACS, compare all edges to twice the cutoff at every stage. |
| Run stops or coordinates become invalid | Inspect stage-specific input and engine log for the first failure. Confirm geometry, force constants, constraints, time step and thermostat/barostat values. Use a fresh directory for retries. |
| Equilibrium check fails or analysis produces NaN | Check actual sampling and units, select a meaningful window, and inspect trend and fluctuation signals. Extend appropriate equilibration or sampling and save the original attempt. |
| Unsupported backend setting | Use [backend support](backend_support.md) to identify the exact stage or interaction requiring a change. An explicit barostat is required by GROMACS NPT. |
| Resume uses wrong files or old molecules | Verify version, source structure, native checkpoints and manifests. Regenerate pre-fix special pairs and use unambiguous stage names and directories. |

Record the engine version, material model, failing input and first relevant diagnostic when reporting a problem. The [known limitations](../known_limitations.md) distinguish current implementation constraints and scientific review items.
