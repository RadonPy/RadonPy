"""Build and validate a small polyethylene cell without an external engine."""

import argparse
from pathlib import Path
import random
from tempfile import mkdtemp

REPEAT_UNIT = "*CC*"
END_GROUP = "*C"
DP = 6
CHAINS = 4
PACKING_DENSITY = 0.035
SEED = 2026


def new_run(output_dir, prefix):
    """Create a run directory without touching any previous outputs."""
    parent = Path(output_dir).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=prefix + "-", dir=parent))


def validate_cell(molecule):
    """Check topology, charges, box and coordinates before saving or running MD."""
    import numpy as np
    from rdkit import Chem

    carbons = 2 * DP + 2
    atoms_per_chain = 3 * carbons + 2
    fragments = Chem.GetMolFrags(molecule)
    if len(fragments) != CHAINS or any(len(part) != atoms_per_chain for part in fragments):
        raise RuntimeError("The cell does not contain the expected capped PE chains.")
    if any(atom.GetIsotope() or atom.GetAtomicNum() not in (1, 6) for atom in molecule.GetAtoms()):
        raise RuntimeError("Unexpected elements or unresolved linker labels.")
    for group in fragments:
        elements = [molecule.GetAtomWithIdx(index).GetAtomicNum() for index in group]
        if elements.count(6) != carbons:
            raise RuntimeError("A chain has an unexpected number of carbon atoms.")
    for atom in molecule.GetAtoms():
        if not atom.HasProp("ff_type") or not all(
            atom.HasProp(key) and np.isfinite(atom.GetDoubleProp(key))
            for key in ("AtomicCharge", "ff_sigma", "ff_epsilon")
        ):
            raise RuntimeError("Missing force-field parameters or non-finite charges.")
    cell = molecule.cell
    box = np.array([cell.xhi - cell.xlo, cell.yhi - cell.ylo, cell.zhi - cell.zlo])
    if not np.isfinite(box).all() or (box <= 0).any():
        raise RuntimeError("The periodic box is invalid.")
    if not np.isfinite(molecule.GetConformer().GetPositions()).all():
        raise RuntimeError("The geometry contains non-finite coordinates.")
    return box


def build_cell():
    """Generate the input to both examples."""
    import numpy as np
    # RadonPy's internal linker checks access this RDKit submodule via Chem.
    import rdkit.Chem.EnumerateStereoisomers
    from radonpy.core import calc, poly, utils
    from radonpy.ff.gaff2 import GAFF2

    random.seed(SEED)
    np.random.seed(SEED)
    unit = utils.mol_from_smiles(REPEAT_UNIT, stereochemistry_control=False)
    end = utils.mol_from_smiles(END_GROUP, stereochemistry_control=False)
    if unit is None or end is None:
        raise RuntimeError("Could not create the monomer or end group.")
    chain = poly.polymerize_rw(
        unit, DP, ter1=end, ter2=end, rollback_shaking=False, retry_opt_step=0
    )
    if chain is None or chain.GetNumAtoms() != 3 * (2 * DP + 2) + 2:
        raise RuntimeError("Chain construction or termination failed.")
    if not GAFF2().ff_assign(chain):
        raise RuntimeError("GAFF2 could not assign chain parameters.")
    calc.assign_charges(chain, charge="gasteiger", opt=False)
    cell = poly.amorphous_cell(chain, CHAINS, density=PACKING_DENSITY, mp=0)
    if cell is None:
        raise RuntimeError("Could not pack the periodic cell.")
    validate_cell(cell)
    return cell


def run_structure(output_dir="runs"):
    """Write a cell and verify that loading its JSON retains the model."""
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import rdMolInterchange
    from radonpy.core import utils

    run = new_run(output_dir, "first-structure")
    molecule = build_cell()
    # A fresh Jupyter kernel can load this extension without binding it on Chem.
    Chem.rdMolInterchange = rdMolInterchange
    path = run / "polyethylene.json"
    utils.MolToJSON(molecule, str(path))
    restored = utils.JSONToMol(str(path))
    if not np.allclose(validate_cell(molecule), validate_cell(restored)):
        raise RuntimeError("The JSON round trip changed the box.")
    assert_round_trip_signature(model_signature(molecule), model_signature(restored))
    if not np.allclose(
        molecule.GetConformer().GetPositions(), restored.GetConformer().GetPositions(),
        rtol=0, atol=1e-4,
    ):
        raise RuntimeError("The JSON round trip changed connectivity or coordinates.")
    print(f"Validated {CHAINS} capped chains and reloaded {path}")
    return path


def model_signature(molecule):
    """Read the ordered chemical and force-field records stored in RadonPy JSON."""
    from radonpy.core import utils

    serialized = utils.MolToJSON_dict(molecule)
    extras = next(extension for extension in serialized["molecules"][0]["extensions"]
                  if extension.get("name") == "radonpy_extention")
    atoms = [(a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge(), str(a.GetChiralTag()))
             for a in molecule.GetAtoms()]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), str(b.GetBondType()), str(b.GetStereo()))
             for b in molecule.GetBonds()]
    return {"atom order": atoms, "connectivity": bonds, **{
        name: extras.get(name, []) for name in ("atoms", "bonds", "angles", "dihedrals", "impropers")
    }}


def assert_round_trip_signature(original, restored):
    """Require exact equality of explicitly serialized parameters and topology."""
    if original.keys() != restored.keys():
        raise RuntimeError("JSON round trip changed the model record types.")
    for section, values in original.items():
        if values != restored[section]:
            raise RuntimeError(f"JSON round trip changed {section}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="runs", help="Parent for a new run directory")
    args = parser.parse_args()
    run_structure(args.output_dir)


if __name__ == "__main__":
    main()
