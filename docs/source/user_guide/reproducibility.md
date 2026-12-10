# Reproducibility

Record the RadonPy version and source revision or archive hash, Python and dependency versions, OS, executable versions and build packages. {py:func}`radonpy.sim.helper.get_version` collects version information; supplement it with executable help/version output and actual accelerator and MPI choices.

| Save | Include |
| --- | --- |
| Model | Repeat-unit SMILES, attachment labels, termini, tacticity or realized copolymer sequence, conformer, charges, force field, DP, chain count and initial cell |
| Protocol | Engine, interaction profile, pressure and temperature, timestep, stage steps, restraints, packing and velocity seeds where available |
| Analysis | Frame/log indices and stride, quantities, files, units, bounds, version, flags and any excluded samples |
| Recovery | Input topology, trajectory, velocities, log, final JSON and backend-specific checkpoint and manifest |

AutoMD's {py:class}`radonpy.sim.helper.IO_Helper` connects metadata, analysis tables and snapshots across stages. Keep the output directory of each attempt and record its decision flag. Use RadonPy JSON for compatible molecule exchange. Use pickle only from trusted producers because loading can execute serialized code. XYZ/PDB coordinates do not preserve all force-field and restart data. Treat parallel reductions and engine translation as possible sources of variation.
