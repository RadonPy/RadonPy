# Advanced and experimental workflows

Amber and GLYCAM support biomolecular workflows. The original `sample_script/` files include peptide, glycan and water-model examples. Inspect their expected inputs, AmberTools programs and InterMol requirements before adapting them. Use model-specific water settings and verify topology and charge instead of assuming GAFF portability.

For chain modification, build and verify the connectivity before assigning parameters and repacking. For crystals, build and inspect the periodic motif and then expand with {py:func}`radonpy.core.poly.super_cell`. For alignment and strain stages use [oriented structures](properties/oriented_structures.md). Custom presets can be assembled with {py:class}`radonpy.sim.md.MD` and the [supported backend stages](backend_support.md).

## Experimental and reserved APIs

{py:mod}`radonpy.dev` contains experimental code. For example, {py:class}`radonpy.dev.sim.preset.tem.NEMD_tensile_modulus` configures a prototype tensile workflow. Evaluate its assumptions, inputs and results independently before relying on it. Some named methods outside the dev namespace are reserved, including Tg analysis modes listed under [known limitations](../known_limitations.md).
