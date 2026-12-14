"""Combine measured density and molecular response, or compute optical response with Psi4."""

import csv
import json
import math
from equilibration import finite_summary
from tutorial_common import (artifact, main, parent_run, qm_options, read_molecule, record_json,
                             EQUILIBRIUM_STAGES, positive, specification)

WAVELENGTHS = [486, 589, 656]
SPEC = specification("S06", __doc__, "PMMA", {
    "index": {"smoke": {"backend": "none", "scope": "explicit diagnostic density, polarizability and molar mass"},
              "scientific": {"backend": "none", "scope": "reuse a static S06 calculation and qualified production density"}},
    "static": {"smoke": {"method": "HF", "basis": "STO-3G"},
               "scientific": {"method": "wb97m-d3bj", "basis": "6-311+G(2d,p)"}},
    "single-point": {"smoke": {"method": "HF", "basis": "STO-3G"},
                     "scientific": {"method": "wb97m-d3bj", "basis": "6-311G(d,p)"}},
    "sos": {"smoke": {"wavelengths_nm": WAVELENGTHS, "states": 5, "p_state": None},
            "scientific": {"wavelengths_nm": WAVELENGTHS, "p_state": 0.003, "method": "cam-b3lyp-d3bj"}},
    "abbe": {"smoke": {"wavelengths_nm": WAVELENGTHS, "states": 5, "p_state": None},
             "scientific": {"wavelengths_nm": WAVELENGTHS, "p_state": 0.003, "method": "cam-b3lyp-d3bj"}},
}, backend="psi4", inputs={
    "index": {"scientific": "S06"},
    **{stage: {"smoke": "S01", "scientific": "S01"} for stage in ("static", "single-point", "sos", "abbe")},
}, extra={**qm_options(), "density_run": dict(default=None, type=str, help="Matching S02/G01 production run"),
          "density": dict(default=None, type=float, help="Diagnostic density g/cm³ for smoke only"),
          "polarizability": dict(default=None, type=float, help="Diagnostic polarizability Å³"),
          "molar_mass": dict(default=None, type=float, help="Diagnostic molar mass g/mol")})


def density(options):
    if options["density_run"]:
        matching = parent_run(dict(options, input_run=options["density_run"]), "S02/G01",
                              stages=(*EQUILIBRIUM_STAGES, "properties"))
        info = matching[1]
        expected_engine = {"S02": "lammps", "G01": "gromacs"}[info["tutorial_id"]]
        if info["settings"]["backend"] != expected_engine:
            raise ValueError("Density backend does not match its generating tutorial.")
        diag = info["diagnostics"]
        value = positive(diag.get("density_g_cm3"), "Upstream density")
        if options["mode"] == "scientific":
            table = json.loads(artifact(matching, "properties").read_text(encoding="utf-8"))
            if diag.get("check_eq") is not True or table.get("check_eq") is not True:
                raise ValueError("The production density did not pass its equilibrium gate.")
            stored = positive(table["properties"].get("density"), "Saved density")
        else:
            with artifact(matching, "thermo").open(encoding="utf-8", newline="") as stream:
                values = [positive(float(row["Density"]), "Thermo density") for row in csv.DictReader(stream)]
            if not values:
                raise ValueError("No density samples in the thermo artifact.")
            stored = math.fsum(values) / len(values)
        if not math.isclose(value, stored, rel_tol=1e-10):
            raise ValueError("Manifest density disagrees with the saved analysis.")
        return value
    if options["mode"] != "smoke":
        raise ValueError("Scientific index requires --density-run from S02 or G01.")
    return positive(options["density"], "Diagnostic --density")


def execute(options, run, parent):
    from radonpy.core import calc
    stage = options["stage"]
    smoke = options["mode"] == "smoke"
    data = {}
    diagnostics = {}
    if stage == "index":
        if (smoke and options["density_run"]) or (not smoke and any(
                options[key] is not None for key in ("density", "polarizability", "molar_mass"))):
            raise ValueError("Smoke index takes three explicit values; scientific index takes upstream runs.")
        rho = density(options)
        if smoke:
            alpha = positive(options["polarizability"], "--polarizability")
            mass = positive(options["molar_mass"], "--molar-mass")
        else:
            if parent[1].get("stage") != "static" or parent[1]["settings"]["backend"] != "psi4":
                raise ValueError("Scientific index requires the S06 static Psi4 stage.")
            values = json.loads(artifact(parent, "optical").read_text(encoding="utf-8"))
            alpha = positive(values.get("qm_polarizability"), "Static polarizability")
            mass = positive(values.get("molar_mass_g_mol"), "Repeat-unit mass")
            if values.get("mass_definition") != "repeat_excluding_linkers":
                raise ValueError("Static optical output lacks the current repeat-unit mass definition.")
        index = float(calc.refractive_index(float(alpha), float(rho), float(mass)))
        data = dict(refractive_index=positive(index, "Lorentz–Lorenz index"),
                    density_g_cm3=rho, qm_polarizability=alpha, molar_mass_g_mol=mass)
    else:
        from radonpy.sim import qm

        mol = read_molecule(artifact(parent, "repeat"))
        needs_density = stage in ("sos", "abbe") or options["density_run"] or options["density"] is not None
        rho = density(options) if needs_density else None
        args = dict(opt=False, omp=options["omp"], memory=options["memory"],
                    work_dir=str(run/"work"), tmp_dir=str(run/"work"))
        if stage == "static":
            raw = qm.polarizability(mol, polar_method="HF" if smoke else "wb97m-d3bj",
                                    polar_basis="STO-3G" if smoke else "6-311+G(2d,p)", **args)
            data = finite_summary(raw, required=("qm_polarizability",))
            mass = positive(float(calc.molecular_weight(mol)), "Repeat-unit mass")
            data.update(molar_mass_g_mol=mass, mass_definition="repeat_excluding_linkers")
            if rho is not None:
                alpha = positive(data["qm_polarizability"], "Static polarizability")
                index = float(calc.refractive_index(float(alpha), float(rho), float(mass)))
                data.update(refractive_index=positive(index, "Lorentz–Lorenz index"), density_g_cm3=rho)
        elif stage == "single-point":
            raw = qm.sp_prop(mol, sp_method="HF" if smoke else "wb97m-d3bj",
                             sp_basis="STO-3G" if smoke else "6-311G(d,p)", **args)
            data = finite_summary(raw)
        else:
            settings = SPEC["stages"][stage][options["mode"]]
            state_options = {"p_state": settings["p_state"]}
            if smoke:
                state_options["n_state"] = settings["states"]
            required = tuple(f"refractive_index_sos_{nm}" for nm in WAVELENGTHS)
            if stage == "sos":
                raw = qm.refractive_index_sos(mol, rho, wavelength=WAVELENGTHS,
                                              td_method="cam-b3lyp-d3bj", **state_options, **args)
            else:
                raw = qm.abbe_number_sos(mol, rho, td_method="cam-b3lyp-d3bj", **state_options, **args)
                required += ("abbe_number_sos",)
            data = finite_summary(raw, required=required)
            if smoke:
                name = "refractive_index_sos" if stage == "sos" else "abbe_number_sos"
                excitations = run/"work"/f"{name}_tddft.json"
                returned = json.loads(excitations.read_text(encoding="utf-8"))
                diagnostics.update(requested_tddft_states=state_options["n_state"],
                                   returned_tddft_states=len(returned))
    path = run / "analyze" / "optical.json"
    record_json(path, data)
    roles = {"optical": path}
    if diagnostics:
        roles["excitations"] = excitations
    if stage in ("sos", "abbe"):
        import pandas as pd
        from tutorial_common import write_plot
        series = {nm: data[f"refractive_index_sos_{nm}"] for nm in WAVELENGTHS}
        frame = pd.DataFrame({"wavelength_nm": list(series), "index": list(series.values())})
        roles["plot"] = write_plot(frame, "wavelength_nm", ["index"], run/"analyze"/"dispersion.png",
                                   "Refractive index", f"{options['material']} {options['mode']} dispersion",
                                   "Vacuum wavelength (nm)")
    details = {"model": {"charge_method": "RESP" if parent else "diagnostic input"},
               "scope": "explicit diagnostic inputs" if stage == "index" and smoke else stage,
               **diagnostics}
    return details, roles


if __name__ == "__main__":
    raise SystemExit(main(SPEC, execute))
