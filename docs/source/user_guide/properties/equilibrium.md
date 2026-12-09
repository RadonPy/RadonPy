# Equilibrium properties

## Quantities and prerequisites

Use an equilibrated periodic cell at the requested temperature and pressure, a production thermo log, and matching topology and trajectory for structure and dielectric analysis. Fluctuation-derived properties depend on the ensemble and sampling.

| Returned keys from `get_all_prop` | Interpretation and units |
| --- | --- |
| `density`, `Rg`, `self-diffusion` | Density in g/cm³, radius of gyration in Å, self-diffusion in m²/s when the required signal is available |
| `Cp`, `Cv` | Mass-specific heat capacities, J/(kg K) |
| `compressibility`, `isentropic_compressibility` | Isothermal and isentropic compressibility, Pa⁻¹ |
| `bulk_modulus`, `isentropic_bulk_modulus` | Bulk moduli, Pa |
| `volume_expansion`, `linear_expansion` | Expansion coefficients, K⁻¹ |
| `r2`, `nematic_order_parameter`, `static_dielectric_const` | Trajectory-based squared end-to-end distance (nm²), dimensionless order and static permittivity |

## Workflow and standard settings

Use the preset analyzer and call {py:meth}`radonpy.sim.lammps.Analyze.get_all_prop` with the run temperature and pressure. The defaults include `init=2000`, `width=2000`, `last=None` and `f_width=2000`. These values govern analysis indices or windows, and depend on log and trajectory sampling frequencies. `save=True` writes the analysis tables, including `eq_prop_data.csv`. Trajectory keys depend on `do_traj`, MDTraj and compatible inputs. [AutoMD](../automd.md) then checks `check_eq()`.

## Quality and backend

Compare block statistics and independent cells, especially for heat capacities and compressibility. Investigate missing or non-finite outputs and verify input ensemble, sampling duration, units, and whether molecules are reconstructed across periodic boundaries. GROMACS analysis consumes the corresponding logs and topology from its own adapter. See [backend support](../backend_support.md).
