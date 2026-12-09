"""Pack a PS and PE blend or a polymer with a molecular solvent."""

import csv
from tutorial_common import (SMOKE, STANDARD, assign_force_field, build_chain, main,
                             molecule, specification, validate_model, write_molecule, write_plot)

SPEC = specification("B04", __doc__, "PS", {
    "pack": {"smoke": {"polymer_count": 2, "second_count": 2},
             "scientific": {"polymer_count": 5, "second_count": 5, "atoms_per_chain": 1000}}
}, extra={"second": dict(default="PE", choices=("PE", "toluene")),
          "second_count": dict(default=None, type=int, help="Override second-component molecule count")})


def execute(options, run, parent):
    import numpy as np
    import pandas as pd
    from rdkit.Chem import Descriptors
    from radonpy.core import poly
    if options["second"] == options["material"]:
        raise ValueError("Choose a second component different from the first.")
    first, dp1 = build_chain(options)
    if options["second"] == "toluene":
        second = assign_force_field(molecule("Cc1ccccc1"), "Gasteiger")
        dp2 = None
    else:
        second, dp2 = build_chain(dict(options, material=options["second"]))
    number = 2 if options["mode"] == "smoke" else 5
    counts = [number, number if options["second_count"] is None else options["second_count"]]
    if min(counts) <= 0:
        raise ValueError("Each component needs at least one molecule.")
    conditions = SMOKE if options["mode"] == "smoke" else STANDARD
    cell = poly.amorphous_mixture_cell([first, second], counts,
                                       density=conditions["packing_density_g_cm3"], mp=0)
    fragments = validate_model(cell, sum(counts), periodic=True)
    if sorted(map(len, fragments)) != sorted([first.GetNumAtoms()]*counts[0] + [second.GetNumAtoms()]*counts[1]):
        raise ValueError("Realized fragment sizes do not match the specified mixture.")
    xyz = cell.GetConformer().GetPositions()
    edges = np.array([cell.cell.dx, cell.cell.dy, cell.cell.dz])
    shortest = min(float(np.linalg.norm(delta - edges*np.round(delta/edges), axis=2).min())
                   for i, group in enumerate(fragments) for other in fragments[i+1:]
                   for delta in [xyz[list(group), None, :] - xyz[None, list(other), :]])
    weights = [Descriptors.MolWt(first)*counts[0], Descriptors.MolWt(second)*counts[1]]
    names = [options["material"], options["second"]]
    rows = [(name, count, count/sum(counts), weight/sum(weights))
            for name, count, weight in zip(names, counts, weights)]
    table = run / "analyze" / "composition.csv"
    with table.open("w", encoding="utf-8", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["component", "molecules", "number_fraction", "mass_fraction"])
        out.writerows(rows)
    chart = write_plot(pd.read_csv(table), "component", ["number_fraction", "mass_fraction"],
                       run / "analyze" / "composition.png", "Fraction", f"{options['mode']} blend composition")
    return {"minimum_periodic_intercomponent_distance_A": shortest, "box_edges_A": edges.tolist(),
            "model": {"dp": dict(zip(names, [dp1, dp2])), "chains": sum(counts),
                      "molecular_composition": dict(zip(names, counts)), "charge_method": "Gasteiger",
                      "force_field": "GAFF2_mod"}}, {
        "cell": write_molecule(cell, run / "save" / "mixture.json"), "composition": table, "plot": chart,
    }


if __name__ == "__main__":
    raise SystemExit(main(SPEC, execute))
