# Overview

RadonPy automates parts of all-atom polymer simulation. Its structure tools
build repeat-unit sequences and pack molecules into cells. Force-field
modules assign parameters and expose descriptors derived from them.

The simulation layer provides quantum chemistry and molecular dynamics
workflows, with backend-specific options and file formats. Presets organize
common preparation, equilibration, and property calculations. See the
[API guide](api_guide.md) for entry points and the
[known limitations](known_limitations.md) for conditions that affect use.

For example, {py:func}`radonpy.core.calc.refractive_index` returns the
dimensionless index from the Lorentz–Lorenz factor $\phi$:

$$
n = \sqrt{\frac{1 + 2\phi}{1 - \phi}}.
$$

For components with input weights $r_i$, the implementation evaluates
$\phi = (4\pi\rho N_A/3)\sum_i r_i\alpha_i/\sum_i r_iM_i$.
It converts polarizability $\alpha_i$ from Å³ to cm³ and uses density
$\rho$ in g/cm³ and molar mass $M_i$ in g/mol.

## From repeat unit to property

Prepare the repeat-unit geometry and charges, build and cap chains, then
assign a force field and pack the periodic cell. Select a backend,
equilibrate, and inspect the log and trajectory before calculating
properties. The [concepts chapter](user_guide/concepts.md) explains the
input model and ensembles. Start with
[the engine-free example](getting_started/first_structure.md) or plan
a research run with the [AutoMD protocol](user_guide/automd.md).
