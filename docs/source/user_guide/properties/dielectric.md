# Dielectric response

## Quantities and prerequisites

The static analysis estimates dimensionless permittivity from equilibrium dipole fluctuations. It needs an equilibrated trajectory, partial charges, periodic cell and an appropriate temperature. The driven calculation measures in-phase and out-of-phase response to an external field and estimates relative permittivity and loss metrics. Retain the polarization time series and field settings.

## Workflow and standard settings

Use [equilibrium trajectory analysis](equilibrium.md) for the static quantity. For the driven workflow, use {py:class}`radonpy.sim.preset.ef_dp.further_Additional` and its `exec_dp` method. AutoMD `6_ef_dp.py` starts from a checked MD state. Defaults include 10 GHz, the z axis, ten waves, NPT and automatic amplitude tuning. Ten waves at 10 GHz give one nominal nanosecond before script rounding and separate tuning. Supply frequency in Hz, field amplitude in V/Å and tuning rate in V/Å/fs. Save real and imaginary response, loss tangent and fit diagnostics, including `r2` and `rmspe`.

## Quality and backend

Check the linear-response range, analyze complete cycles and compare directions when the material is anisotropic. Test sensitivity to the amplitude and time window. The optional optical correction uses refractive-index information. Scientific interpretation and fit conventions remain review topics. The GROMACS low-level adapter accepts constant and cosine fields and rejects the linear ramp used by AutoMD's default tuning. See the [backend table](../backend_support.md).
