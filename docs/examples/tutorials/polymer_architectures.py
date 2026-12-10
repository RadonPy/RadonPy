"""Compare capped homopolymers and three PE/PS architectures."""

from tutorial_common import (MATERIALS, STANDARD, assign_force_field, build_chain,
                             draw_molecule, main, molecule, record_json, specification, write_molecule)

SPEC = specification("B03", __doc__, "PS", {
    "chains": {"smoke": {"copolymer_size": 3}, "scientific": {"atoms_per_chain": 1000}},
}, extra={"tacticity": dict(default="atactic", choices=("atactic", "isotactic", "syndiotactic"))})


def composition(model):
    """Count repeat and terminal residues in the generated molecule."""
    from collections import Counter
    residues = set()
    for atom in model.GetAtoms():
        info = atom.GetPDBResidueInfo()
        if info is not None:
            residues.add((info.GetResidueNumber(), info.GetResidueName().strip()))
    return dict(Counter(name for _, name in sorted(residues)))


def execute(options, run, parent):
    from radonpy.core import poly
    homos = {}
    roles = {}
    for name in MATERIALS:
        selected = dict(options, material=name)
        tacticity = options["tacticity"] if name != "PE" else "atactic"
        mol, dp = build_chain(selected, tacticity=tacticity)
        expected = dp * (molecule(MATERIALS[name]["repeat"]).GetNumAtoms() - 2) + 8
        if mol.GetNumAtoms() != expected:
            raise ValueError(f"{name}: capped chain has an unexpected atom count.")
        stereo = poly.get_tacticity(mol) if name != "PE" else None
        homos[name] = dict(dp=dp, atoms=mol.GetNumAtoms(), tacticity=stereo)
        roles[name + "_chain"] = write_molecule(mol, run / "save" / (name + ".json"))
        if name == options["material"]:
            roles["structure_image"] = draw_molecule(mol, run / "analyze" / (name + ".png"))
    units = [molecule(MATERIALS[key]["repeat"]) for key in ("PE", "PS")]
    end = molecule("*C")
    n = 3
    if options["mode"] == "scientific":
        n = max(1, int(poly.calc_n_from_num_atoms(
            units, STANDARD["atoms_per_chain"], ratio=[0.5, 0.5], terminal1=end, terminal2=end
        )) // 2)
    shared = dict(ter1=end, ter2=end, res_name=["PE", "PS"],
                  rollback_shaking=False, retry_opt_step=0, tacticity=options["tacticity"])
    alternating = poly.copolymerize_rw(units, n, **shared)
    random_chain = poly.random_copolymerize_rw(units, 2*n, ratio=[0.5, 0.5], **shared)
    blocks = poly.block_copolymerize_rw(units, [n, n], **shared)
    realized = {}
    for name, model in (("alternating", alternating), ("random", random_chain), ("block", blocks)):
        model = assign_force_field(model, "Gasteiger")
        counts = composition(model)
        if counts.get("PE", 0) + counts.get("PS", 0) != 2*n:
            raise ValueError(f"{name}: repeat residues do not match the specified length.")
        realized[name] = counts
        roles[name] = write_molecule(model, run / "save" / (name + ".json"))
    summary = run / "analyze" / "composition.json"
    record_json(summary, {"homopolymers": homos, "copolymer_input_fraction_PE_PS": [0.5, 0.5],
                          "copolymer_realized_residues": realized})
    roles["composition"] = summary
    return {"model": {"charge_method": "Gasteiger", "force_field": "GAFF2_mod"},
            "realized": realized}, roles


if __name__ == "__main__":
    raise SystemExit(main(SPEC, execute))
