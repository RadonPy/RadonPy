# Molecular dynamics

Prepare a molecule with coordinates, topology, force-field parameters and explicit charges, and check its periodic cell. Start each independent calculation in a new work directory so inputs, output and restarts belong to one run.

1. Create {py:class}`radonpy.sim.md.MD` with the model and interaction settings. Append minimization with {py:meth}`radonpy.sim.md.MD.add_min` and MD stages with {py:meth}`radonpy.sim.md.MD.add_md`. Specify temperature, pressure, time step and number of steps in applicable ensembles.
2. Choose the engine through {py:func}`radonpy.sim.md_wrapper.MD_solver`. The backend generates input and runs it. For simple workflows use {py:func}`radonpy.sim.md.quick_energy`, {py:func}`radonpy.sim.md.quick_min`, {py:func}`radonpy.sim.md.quick_nve`, {py:func}`radonpy.sim.md.quick_nvt` or {py:func}`radonpy.sim.md.quick_npt`. Prepare velocities when starting dynamics from a minimized geometry.
3. Verify process status, stage completion in the log, finite energies and coordinates, and expected trajectory and restart outputs. Use {py:func}`radonpy.sim.md_wrapper.MD_analyzer` for a compatible log and trajectory. Choose the analysis window after equilibration.

Use [LAMMPS](lammps.md) by default and consult [GROMACS](gromacs.md) before translating a workflow. NPH, pressure ramps, controls for cell shape and raw engine commands differ. Retain input, logs, trajectory, final coordinates, velocities and restart files. Leave `tmp_clear`, `no_traj` and `del_traj` off while learning the workflow or diagnosing a run.
