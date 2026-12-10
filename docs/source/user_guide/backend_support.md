# Backend support

LAMMPS is standard. GROMACS is a supported alternative for compatible models and stages. “Supported” indicates a path in the current implementation. “Conditional” identifies requirements on its use. Validation is scoped to the actual test, model and executable. See [LAMMPS setup](lammps.md), [GROMACS setup](gromacs.md) and [known limitations](../known_limitations.md).

| Feature | LAMMPS | GROMACS |
| --- | --- | --- |
| Force fields, cell and charge | supported; force-field and stage dependent | conditional; neutral orthorhombic GAFF/GAFF2/GAFF2_mod; finite supported parameters; edges greater than twice the cutoff |
| Single-point energy and forces | supported; suitable pair and bonded styles | conditional; compatible periodic input |
| Minimization | supported; supported LAMMPS minimizer | conditional; cg or sd |
| NVE | supported; initialize velocities | conditional; compatible periodic cell |
| NVT | supported; model and thermostat settings | conditional; supported thermostat and cell |
| NPT | supported; includes MTK/Nose-Hoover settings | conditional; explicit C-rescale or Parrinello-Rahman and positive compressibility |
| NPH | supported; compatible LAMMPS model | unsupported; adapter rejects NPH |
| Constraints and thermostats | conditional; SHAKE requires RIGID | conditional; H-bond constraints and Nose-Hoover/csvr/Langevin with supported stages |
| Barostats and pressure ramps | conditional; stage-specific pressure settings | conditional; anisotropy only with Parrinello-Rahman, shared damping; no ramps or MTK |
| Accelerators | conditional; depends on build, package and preset | conditional; zero or one GPU, external MPI requires matching build |
| Restart and trajectory | supported; native restart, log and trajectory | conditional; native checkpoint/manifest and original molecule for resume |
| EQ21step and additional EQ | supported; compatible prepared cell | conditional; explicit barostat and supported stages |
| Glass transition | supported; TGMD protocol and fit | conditional; NPT settings, compatible cooling schedule |
| Solubility parameters | conditional; TALLY and matching inputs | conditional; separate native rerun path |
| Thermal conductivity (NEMD) | conditional; LAMMPS presets; PPPM and compatible compute styles required for decomposition | unsupported; LAMMPS-specific presets |
| Thermal conductivity (Green–Kubo) | conditional; CPU finite-range CHARMM switching; no KSpace | unsupported; LAMMPS-specific presets |
| Static dielectric | conditional; equilibrated trajectory and partial charges | conditional; compatible converted trajectory and charges |
| Dynamic dielectric | conditional; constant, periodic and tuning stages | conditional; low-level constant/cosine; excludes linear tuning ramp |
| Deformation | conditional; selected preset, cell and axis | conditional; isotropic final NVT or single-axis strain rate, remap x and constrained pressure control |
| Development APIs | experimental; workflow specific | unknown; verify each prototype separately |

The Getting Started runs cover only the examples described on their pages. Engine-independent tests check model generation, input translation and analysis branches. The December 2026 integration report included both successes and failures. Production validation and numerical comparisons, including the portable interaction profile, depend on the material and protocol.

Short CPU Green–Kubo and MP/Langevin NEMD engine checks passed. The native solubility reruns completed on both backends, but nonfinite electrostatic components prevented a complete analysis.
