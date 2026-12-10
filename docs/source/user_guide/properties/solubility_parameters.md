# Solubility parameters

## Quantities and prerequisites

The Hildebrand solubility parameter is the square root of cohesive energy density. The analysis also estimates dispersion and electrostatic contributions. It reports solubility parameters in MPa½. Use an equilibrated periodic system and its saved trajectory, topology and volume history. The method compares system energy with intramolecular energy estimates.

## Workflow and standard settings

{py:class}`radonpy.sim.preset.sp.Rerun` re-evaluates trajectory frames. LAMMPS requires TALLY. AutoMD `5_sp.py` sets `mpi=16` in the script. This is an execution resource choice. The native GROMACS branch uses its own rerun implementation. Pass analysis bounds via `analysis_kwargs` to {py:meth}`radonpy.sim.preset.sp.Rerun.exec`. {py:meth}`radonpy.sim.preset.sp.SPMD_analysis.Solubility_Parameter` defaults to `init=2000` and `last=None`. For short logs, inspect the sample count before selecting bounds. Keep the returned properties and analysis files with the analyzed trajectory.

## Quality and backend

The intramolecular sample covers at most 31 molecules. Energy and volume normalization use the full system molecule count. Check the sampling of species in mixed systems and the correspondence of the frames and volume data. Negative component contributions, mismatched counts, invalid volume or too few records can produce NaN or an error. Compare blocks and replicate cells before interpreting values. See [backend support](../backend_support.md) and [known limitations](../../known_limitations.md).

Short LAMMPS and GROMACS native reruns completed but produced nonfinite electrostatic components. Both execution records remain FAIL. Treat the individual outputs as diagnostics and inspect the energy contributions and sampling together.
