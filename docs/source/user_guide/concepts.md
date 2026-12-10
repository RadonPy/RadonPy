# Concepts

An RDKit `Mol` stores atoms, bonds and their attributes. A conformer stores one set of Cartesian coordinates for the molecule. Turning a SMILES into a 3D conformer gives a geometry. MD also needs a topology with atom types, partial charges and parameters for bonded and nonbonded interactions.

A polymer repeat-unit SMILES uses attachment points, for example `*CC*` for the two ends of a polyethylene repeat unit. RadonPy converts these to internal linker representations when preparing the unit. Chain construction consumes the attachment points and termination replaces the remaining ones with end groups. Add explicit hydrogens for the all-atom model. Degree of polymerization (DP) counts repeat units. Total atoms also depend on hydrogens and end groups.

A periodic cell repeats in all directions. The volume, density and image convention affect interactions. Wrapped coordinates stay inside the periodic box. Unwrapped coordinates track displacement across cell boundaries. Reconstruct whole molecules when computing sizes or orientations. The generated LAMMPS workflows use `real` units, including Å, fs, K, atm and kcal/mol. GROMACS writes native nm, ps, bar and kJ/mol, and its adapter translates supported outputs to RadonPy conventions.

| Ensemble | What is controlled | Typical use |
| --- | --- | --- |
| NVE | Number of atoms, volume and total energy | Integration checks or sampling after preparation |
| NVT | Number of atoms, volume and temperature | Relax or sample at a specified volume |
| NPT | Number of atoms, pressure and temperature | Relax density and sample at a chosen state |
| NPH | Number of atoms, pressure and enthalpy | Specialized workflows subject to backend support |

Packing and velocity initialization use random numbers. Record the seeds where the workflow exposes them, and retain each prepared structure. Versions, platform, parallel reduction and engine can change trajectories even with controlled seeds. See [reproducibility](reproducibility.md).
