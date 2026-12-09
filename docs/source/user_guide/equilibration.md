# Equilibration

Use the [equilibration tutorial](../tutorials/scientific/equilibration.md) to practice a short cell run or prepare the production protocol.

Begin with a checked packing. {py:class}`radonpy.sim.preset.eq.EQ21step` relaxes the initial structure, cycles temperature and pressure through seven groups of three stages, then samples at the target state. The normal AutoMD entry point is `1_eq.py`. Use {py:class}`radonpy.sim.preset.eq.Annealing` when an explicit annealing path is intended and {py:class}`radonpy.sim.preset.eq.Additional` for additional sampling from a valid state.

| Setting | Default used by AutoMD | Interpretation |
| --- | --- | --- |
| Initial packing density | 0.05 g/cm³ | Passed to packing; the library's default is 0.1 g/cm³ |
| Target cell density for preparation | 0.8 g/cm³ | `f_density`, used for the initial compression setup |
| Final state / high temperature | 300 K, 1 atm / 600 K | State points, adjustable for the material |
| Compression pressure scale | 50,000 atm | Six multipliers `0.02, 0.60, 1.00, 0.50, 0.10, 0.01`, then the final target pressure |
| Stage steps | `(50000,50000,50000)`; `(50000,100000,50000)` twice; `(50000,100000,5000)`; `(5000,10000,5000)` twice; `(5000,10000,800000)` | Each triple is hot NVT, target-temperature NVT, then NPT |
| Integration step / sampling | 1 fs / `eq_step=5` | `eq_step` is converted to millions of integration steps for sampling |
| Retry count | 0 initial, 2 restart | `2_rst_eq.py` also interprets an explicit 0 as 2 |

A GROMACS NPT stage needs a supported explicit barostat. Choose cell dimensions and pressure settings compatible with all stages. See the [backend comparison](backend_support.md).

Retain the final structure, production thermo log, trajectory and optional checkpoints. Call `analyze()` on the preset and then {py:meth}`radonpy.sim.lammps.Analyze.get_all_prop` with the actual temperature and pressure and an appropriate analysis interval. The analysis returns a property dictionary. Call {py:meth}`radonpy.sim.lammps.Analyze.check_eq` after analysis. It returns a boolean based on implemented variation and trend checks for the available quantities, including energy, density and optional signals. An unavailable diagnostic, unstable trace or too few samples calls for review of the log and analysis window. A passing check is a screening criterion. Inspect density, energy, temperature and slow observables before interpreting results.

Use {py:func}`radonpy.sim.preset.eq.get_final_idx` and {py:func}`radonpy.sim.preset.eq.restore` to find and restore prior RadonPy output as appropriate. `2_rst_eq.py` uses saved state and {py:class}`radonpy.sim.helper.IO_Helper` records. An additional run starts new sampling from that state. For a native continuation of an interrupted run, retain the corresponding engine restart files and original inputs. For [research protocols and branching](automd.md), record each attempt and its acceptance flags.
