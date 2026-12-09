# Optical properties

## Quantities and prerequisites

Molecular polarizability describes electronic response (reported as a volume in Å³). Refractive index and Abbe number are dimensionless. Prepare a geometry and suitable QM method and basis. For the index, use a density in g/cm³ consistent with the material, and match the polarizability, molar mass and composition weight of each component.

## Workflow and standard settings

- {py:func}`radonpy.sim.qm.sp_prop` computes single-point electronic properties. {py:func}`radonpy.sim.qm.polarizability` computes static response. AutoMD sets `opt=False` for the already optimized geometry.
- {py:func}`radonpy.sim.qm.polarizability_sos` computes sum-over-states response. {py:func}`radonpy.sim.qm.refractive_index_sos` combines it with density. `wavelength=None` selects the static path without a wavelength suffix. Specified wavelengths in nm use integer nm suffixes. Avoid different inputs that map to the same key. SOS JSON goes to the explicit save directory, then the work directory, then the current directory.
- {py:func}`radonpy.sim.qm.refractive_index` combines static response and density. Given polarizability and masses, {py:func}`radonpy.core.calc.refractive_index` applies the [Lorentz–Lorenz relation](../../overview.md) directly.
- {py:func}`radonpy.sim.qm.abbe_number_sos` uses visible dispersion. {py:func}`radonpy.sim.qm.abbe_number_cc2` needs a CC2-capable calculation path. Verify the solver before selecting it. AutoMD's optional TD-DFT uses 486, 589 and 656 nm, `cam-b3lyp-d3bj` and `p_state=0.003`.

## Quality and backend

Verify geometry, units, density and convergence with selected states. Near absorption, or when the index difference in the Abbe ratio is small, verify stability carefully. The MD backend supplies density and the QM implementation supplies electronic response. See [molecular preparation](../molecular_preparation.md) and the [AutoMD protocol](../automd.md).
