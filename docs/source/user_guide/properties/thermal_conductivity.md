# Thermal conductivity

## Quantities and prerequisites

Use an equilibrated periodic model large enough to support a thermal gradient. {py:class}`radonpy.sim.preset.tc.NEMD_MP` swaps kinetic energy to drive reverse nonequilibrium heat transport. The analysis fits a gradient (K/m) and combines it with flux (W/m²) to estimate conductivity in W/(m K). Retain the log and the temperature and heat-flux profiles.

## Workflow and standard settings

AutoMD `3_tc.py` runs `exec(decomp=True, ...)` followed by {py:meth}`radonpy.sim.preset.tc.NEMD_MP_Analyze.calc_tc` with `decomp=True, save=True`. Library defaults used there are 5,000,000 integration steps at 0.2 fs, plus 500,000 decomposition steps. The analysis defaults to `init=4000` records and the end of the data unless `last` is supplied. Check `Tgrad_check` and the fitted intervals in the analysis. AutoMD records the gradient check as `check_tc`.

For reverse NEMD, `Tgrad_check` is determined by the linearity of the time-averaged temperature profile in both directions. `Tgrad_rate`, the fraction of individual profile blocks passing the linearity criterion, is reported for diagnostic purposes only and does not affect `check_tc`.

This avoids preferential rejection of highly conductive materials, for which temperature fluctuations can be large relative to the mean temperature gradient.

## Quality and backend

Verify a steady flux and a resolved gradient, compare sampling windows and system lengths, and inspect anisotropy and uncertainty over independent cells. {py:class}`radonpy.sim.preset.tc.NEMD_Langevin` applies hot/cold thermostat regions; {py:class}`radonpy.sim.preset.tc.EMD_GK` uses equilibrium correlations. These presets generate LAMMPS input.

These thermal conductivity presets currently use LAMMPS and are not available through the GROMACS backend.

Heat-flux decomposition requires compatible LAMMPS compute styles. When KOKKOS would otherwise be used, RadonPy automatically selects CPU execution for NEMD heat-flux decomposition and Green–Kubo calculations.

The input-generation issues identified in earlier NEMD integration tests have been corrected in the current implementation. Short post-fix MP and Langevin engine tests passed. Scientific validation still requires converged gradients and heat fluxes, independent cells and checks on component decomposition.

Before interpreting the calculated thermal conductivity, check the temperature gradient, heat-flux convergence, system-size dependence, and reproducibility across independent simulations.

See [backend support](../backend_support.md) and [known limitations](../../known_limitations.md).

## Green–Kubo electrostatics

The CPU Green–Kubo preset uses `lj/charmm/coul/charmm` with 8 Å and 12 Å default switching cutoffs and no KSpace solver because centroid stress cannot use long-range KSpace. NEMD retains PPPM. The preset disables INTEL acceleration because its pair implementation lacks per-atom stress support. KOKKOS selects the CPU fallback. An earlier PE smoke test produced finite conductivity and autocorrelation profiles. Cutoff dependence and convergence of the correlation integral still require quantitative validation.
