"""Stretch a periodic cell and inspect the realized strain and directional response."""

import math
from equilibration import model_metadata
from tutorial_common import (engine_args, finite_table, main, runtime_options, specification,
                             state_from, validate_model, write_molecule, write_plot)

SHORT = dict(time_step=1.0, init_temp=300.0, max_temp=310.0, heating_step=50, relax_step=100,
             deform_rate=5e-6, deform_step=200, cooling_step=50, interval_temp=10)
RESEARCH = dict(time_step=1.0, init_temp=300.0, max_temp=500.0, heating_step=100000, relax_step=500000,
                deform_rate=5e-6, deform_step=100000, cooling_step=500, interval_temp=10)
SPEC = specification("S08", __doc__, "PE", {
    "deform": {"smoke": SHORT, "scientific": RESEARCH},
    "follow-up": {"smoke": {"steps": 200, "field_axis": "x", "fit": False},
                  "scientific": {"steps": 1000000, "field_axis": "x", "frequency_Hz": 1e10}},
}, backend="lammps", inputs={"deform": {"smoke": "S02", "scientific": "S02"},
                             "follow-up": {"smoke": "S08", "scientific": "S08"}},
    extra={**runtime_options("lammps"), "axis": dict(default="x", choices=("x", "y", "z"))})


def execute(options, run, parent):
    from radonpy.sim.preset import elong
    axis = options["axis"]
    deform = options["stage"] == "deform"
    mol = state_from(parent, backend="lammps", require_quality=deform, oriented=not deform)
    smoke = options["mode"] == "smoke"
    params = SPEC["stages"][options["stage"]][options["mode"]]
    common = dict(work_dir=str(run/"work"), solver_path=options["solver_path"], axis=axis, idx=3)
    (run/"work"/"analyze").mkdir()
    if deform:
        lateral = {f"p{direction}_{parameter}": value
                   for direction in "xyz" if direction != axis
                   for parameter, value in (("start", 1.0), ("stop", 1.0), ("dump", 1000.0))}
        intervals = dict(dump_freq=10, hthermo_freq=10, dthermo_freq=10,
                         drthermo_freq=10, cthermo_freq=10) if smoke else {}
        strain = params["deform_rate"]*params["deform_step"]*params["time_step"]
        job = elong.Deformation(mol, deform_strain=strain, **common)
        result = job.exec_deform(**params, **engine_args(options), **intervals, **lateral)
        analysis = elong.Deformation_Analysis(**common, deform_strain=strain)
        _, deformation = analysis.log_extraction()
        frame = finite_table(deformation, ["Time", "v_EngStrain", "v_GamNsurf"], 5)
        roles = {}
        actual = float(frame["v_EngStrain"].iloc[-1])
        if not math.isfinite(actual) or actual <= 0:
            raise ValueError("No positive strain in the deformation stage.")
        roles["plot"] = write_plot(frame, "v_EngStrain", ["v_GamNsurf"], run/"analyze"/"strain.png",
                                   "Normal stress–length contrast (mN/m)",
                                   f"{options['material']} {options['mode']} {axis}-deformation", "Engineering strain")
        diag = {"requested_strain": strain, "realized_strain": actual}
    else:
        if parent[1]["stage"] != "deform":
            raise ValueError("Follow-up needs the relaxed cell from the deform stage.")
        job = elong.further_Additional(mol, freq=1e10, evalue=0.001, process="dp", **common)
        job.exec_dp(eq_step=params["steps"]/1e6, time_step=1, thermo_freq=10 if smoke else 1000,
                    dump_freq=10 if smoke else 1000, **engine_args(options))
        result = job.mol
        logs = job.log_reader()(log_file=str(run/"work"/job.log_file))
        frame = finite_table(logs.dfs[-1], ["Time", f"v_mu{axis}"], 10)
        roles = {}
        if not smoke:
            fit = job.dipole_anal(printout=False, save=False)
            finite_table(fit, ["real part of permittivity", "imaginary part of permittivity"], 1)
            roles["fit"] = run/"analyze"/"directional_fit.csv"
            fit.to_csv(roles["fit"], index=False)
        diag = {"scope": "direction-specific response on relaxed deformed cell"}
    validate_model(result, periodic=True)
    table = run/"analyze"/"trace.csv"
    frame.to_csv(table)
    roles.update(trace=table, cell=write_molecule(result, run/"save"/"cell.json"))
    return {"model": model_metadata(parent), "axis": axis, **diag}, roles


if __name__ == "__main__":
    raise SystemExit(main(SPEC, execute))
