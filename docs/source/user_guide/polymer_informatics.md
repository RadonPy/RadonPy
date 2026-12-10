# Polymer informatics

The [force-field descriptor tutorial](../tutorials/applications/forcefield_descriptors.md) compares the feature distributions for PE, PS and PMMA.

For structure comparison, generate capped or cyclic oligomer SMILES with {py:func}`radonpy.core.poly.make_linearpolymer` or {py:func}`radonpy.core.poly.make_cyclicpolymer`. Use {py:func}`radonpy.core.poly.full_match_smiles` for full matching, {py:func}`radonpy.core.poly.substruct_match_smiles` for motif screening, and {py:func}`radonpy.core.poly.extract_mainchain` and {py:func}`radonpy.core.poly.monomerization_smiles` for repeat-unit normalization tasks. {py:func}`radonpy.core.poly.polyinfo_classifier` assigns rule-based structure classes. Database entries and experimental values require independent provenance.

## Force-field descriptors

Construct {py:class}`radonpy.ff.descriptor.FF_descriptor` with a compatible force-field instance. {py:meth}`radonpy.ff.descriptor.FF_descriptor.get_param_list` collects unscaled parameter samples from a prepared molecule. {py:meth}`radonpy.ff.descriptor.FF_descriptor.get_param_mp` prepares oligomers from SMILES, scales their distributions and pads unequal lengths with NaN. The ordered groups cover masses, charges, Lennard-Jones ε and σ, bond constants and lengths, an optional polar bond term, angle constants and equilibrium angles, and torsional amplitudes. There are 10 groups with the polar term and 9 without it. Inspect failed SMILES and discard or handle unavailable rows consistently. `ignoreH` changes which atom and bonded samples enter the distributions.

Use {py:meth}`radonpy.ff.descriptor.FF_descriptor.ff_summary_statistics` for fixed-size summaries or {py:meth}`radonpy.ff.descriptor.FF_descriptor.ff_kernel_mean` for distributions embedded across kernel grid points. {py:meth}`radonpy.ff.descriptor.FF_descriptor.Step` implements a rectangular step kernel that returns
one when `-sigma < x - xm <= sigma` and zero otherwise. Use `ffss_desc_names` or `ffkm_desc_names` to track feature order, and preserve `polar`, scaling, oligomer, grid and mixture weights with the output. Test feature weights and names by composition for copolymers. `minepy` is optional for association analysis and is not needed for these descriptor calculations.

The [original descriptor manual and transfer-learning notebook](../resources.md) give historical context. Check the current API before reproducing the examples. Keep train/test splits, data lineage and simulation-to-experiment assumptions separate from descriptor generation.
