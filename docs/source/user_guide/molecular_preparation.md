# Molecular preparation

Start with {py:func}`radonpy.core.utils.mol_from_smiles`. Inspect the valence, attachment points, stereochemistry and explicit hydrogens before building a chain. Use {py:func}`radonpy.sim.qm.conformation_search` when conformer choice matters. It generates and filters candidates, can minimize with MM and optimize selected geometries with QM, and returns an updated molecule with energies. Keep the conformer ID used for subsequent calculations.

| Charge method | Inputs and purpose |
| --- | --- |
| Gasteiger or zero | Low-cost construction and diagnostic tests. Set `opt=False` if geometry optimization is unnecessary. |
| RESP or ESP | Electronic structure and an electrostatic potential fit. RESP is the research default in AutoMD. Check Psi4, the RESP dependency, charge and multiplicity. |
| Mulliken or Löwdin | Population-based charges that depend on the method and basis. Record their choice with the force field. |

{py:func}`radonpy.sim.qm.assign_charges` defaults to RESP. {py:func}`radonpy.core.calc.assign_charges` defaults to Gasteiger. Both operate on the supplied molecule and can write the `AtomicCharge` atom property (elementary charge). When QM optimization is enabled, coordinates can also change. Make a copy if the original geometry is needed. For research workflows, confirm the lengths, finite charges and intended total charge before constructing the cell. The [AutoMD protocol](automd.md) records the actual fitting basis and optimization choices.

Keep the charged repeat unit and each terminal template as RadonPy JSON using {py:func}`radonpy.core.utils.MolToJSON`, then reload with {py:func}`radonpy.core.utils.JSONToMol`. Check the conformer and atom attributes after loading. A coordinate file alone omits force-field and linker metadata.
