"""Generate conformers and RESP charges for a repeat unit and methyl terminus."""

from tutorial_common import (MATERIALS, draw_molecule, main, molecule, qm_options,
                             record_json, specification, write_molecule)

SPEC = specification("S01", __doc__, "PS", {
    "resp": {"smoke": {"conformers": 3, "dft_conformers": 1, "optimization": "HF/STO-3G",
                       "RESP": "HF/6-31G(d)"},
             "scientific": {"conformers": 1000, "dft_conformers": 4,
                            "optimization": "wb97m-d3bj/6-31G(d,p)", "RESP": "HF/6-31G(d)"}},
}, backend="psi4", extra={**qm_options(), "solver_path": dict(default=None, type=str,
                                                          help="LAMMPS path for scientific MM preoptimization")})


def execute(options, run, parent):
    import math
    import numpy as np
    import psi4
    from radonpy.core import calc
    from radonpy.ff.gaff2_mod import GAFF2_mod
    from radonpy.sim import qm_wrapper
    from radonpy.sim import qm
    recipe = MATERIALS[options["material"]]
    smoke = options["mode"] == "smoke"
    method, basis = ("HF", "STO-3G") if smoke else ("wb97m-d3bj", "6-31G(d,p)")
    scratch = run / "work"
    resources = dict(work_dir=str(scratch), tmp_dir=str(scratch), memory=options["memory"])
    roles = {}
    summary = {}
    for role, smiles, label in (("repeat", recipe["repeat"], "monomer1"),
                                ("terminus", recipe["terminus"], "ter1")):
        model = molecule(smiles)
        if role == "repeat":
            model, energies = qm.conformation_search(
                model, ff=None if smoke else GAFF2_mod(), nconf=3 if smoke else 1000,
                dft_nconf=1 if smoke else 4, opt_method=method, opt_basis=basis,
                solver_path=options["solver_path"], mpi=1, omp=options["omp"],
                etkdg_omp=1, psi4_omp=options["omp"], log_name=label,
                total_charge=0, total_multiplicity=1, **resources)
            energies = np.asarray(energies, dtype=float)
            if model is None or not energies.size or not np.isfinite(energies).any():
                raise ValueError("Conformer search returned no finite energy.")
        ok = qm.assign_charges(model, charge="RESP", opt=role == "terminus", opt_method=method,
                               opt_basis=basis, charge_method="HF", charge_basis="6-31G(d)",
                               total_charge=0, total_multiplicity=1, omp=options["omp"],
                               log_name=label, **resources)
        charges = [atom.GetDoubleProp("AtomicCharge") for atom in model.GetAtoms()]
        if ok is False or not all(map(math.isfinite, charges)) or abs(sum(charges)) > 0.001:
            raise ValueError(f"RESP did not produce finite, neutral charges for {role}.")
        roles[role] = write_molecule(model, run / "save" / (label + ".json"))
        summary[role] = {"atoms": model.GetNumAtoms(), "total_charge_e": sum(charges), "multiplicity": 1}
    path = run / "analyze" / "qm_settings.json"
    record_json(path, dict(models=summary, optimization=[method, basis], resp=["HF", "6-31G(d)"],
                           psi4_version=psi4.__version__))
    roles["qm_metadata"] = path
    roles["structure_image"] = draw_molecule(model, run / "analyze" / "terminus.png")
    return {"engine_version": psi4.__version__, "model": {"charge_method": "RESP"},
            "scope": "conformer selection and fitted repeat/terminus charges"}, roles


if __name__ == "__main__":
    raise SystemExit(main(SPEC, execute))
