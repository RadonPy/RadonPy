"""Analyze static fluctuations and frequency-dependent electric-field response."""

import json
import math
from equilibration import model_metadata
from tutorial_common import (artifact, engine_args, finite_table, main, parent_run, record_json,
                             positive, runtime_options, specification, state_from, validate_model, write_molecule, write_plot)

FIELD = dict(freq_Hz=1e10, axis="z", cycles=10, ensemble="npt", time_step_fs=1.0,
             tuning_rate_V_A_fs=2e-7, tuning_max_V_A=1.0)
SPEC = specification("S07", __doc__, "PMMA", {
    "static": {"smoke": {"scope": "finite dipole fluctuation diagnostic"},
               "scientific": {"scope": "production trajectory fluctuation analysis"}},
    "field": {"smoke": dict(FIELD, steps=200, amplitude_V_A=0.001, fit=False),
              "scientific": dict(FIELD, amplitude_V_A="auto", fit=True)},
}, backend="lammps", inputs={"static": {"smoke": "S02/G01", "scientific": "S02/G01"},
                             "field": {"smoke": "S02", "scientific": "S02"}},
    extra={**runtime_options("lammps"),
           "amplitude": dict(default=None, type=float, help="Field in V/Å; scientific default uses tuning"),
           "optical_run": dict(default=None, type=str, help="Matching S06 run for optional optical correction")})


def execute(options, run, parent):
    from radonpy.sim.md_wrapper import MD_analyzer
    from radonpy.sim.preset import ef_dp
    smoke = options["mode"] == "smoke"
    static = options["stage"] == "static"
    optical = None
    if options["optical_run"]:
        if smoke or static:
            raise ValueError("--optical-run applies to scientific field fitting only.")
        opt = parent_run(dict(options, input_run=options["optical_run"]), "S06", stages=("static", "index"))
        settings = opt[1]["settings"]
        if settings["backend"] != {"static": "psi4", "index": "none"}[opt[1]["stage"]]:
            raise ValueError("Invalid backend for static optical correction.")
        lineage = opt[1].get("lineage", [])
        static_input = opt[1]["stage"] == "static" or any(
            item.get("tutorial_id") == "S06" and item.get("stage") == "static"
            and item.get("artifact_role") == "optical" and item.get("radonpy") == opt[1]["radonpy"]
            for item in lineage)
        density_input = any(
            item.get("tutorial_id") in ("S02", "G01") and item.get("artifact_role") == "properties"
            and item.get("stage") in ("equilibrate", "additional", "properties")
            and item.get("radonpy") == opt[1]["radonpy"] for item in lineage)
        if not (static_input and density_input):
            raise ValueError("Optical correction requires static response and qualified density lineage.")
        values = json.loads(artifact(opt, "optical").read_text(encoding="utf-8"))
        optical = {"refractive_index": positive(values.get("refractive_index"), "Static refractive index")}
    mol = state_from(parent, backend=None if static else "lammps")
    roles = {}
    if static:
        engine = parent[1]["settings"]["backend"]
        log = str(artifact(parent, "thermo_log"))
        analyzer = MD_analyzer(md_analyzer=engine,
                               log_file=log.removesuffix(".gmx.json") if engine == "gromacs" else log,
                               traj_file=str(artifact(parent, "trajectory")),
                               pdb_file=str(artifact(parent, "pdb")), dat_file=str(artifact(parent, "topology")))
        analyzer.read_traj()
        analyzer.get_partial_charges()
        n = analyzer.traj.n_frames
        init = 0 if smoke else 2000
        if n-init < (5 if smoke else 50):
            raise ValueError("Too few trajectory frames for the static dielectric sampling window.")
        _, stat = analyzer.analyze_traj(analyzer.traj, "dielectric", init=init,
                                        width=min(2000, (n-init)//2), temp=300, charges=analyzer.charges,
                                        printout=False, save=str(run/"analyze"))
        value = float(stat["mean"])
        if not math.isfinite(value):
            raise ValueError("Static dielectric estimate is not finite.")
        diag = {"static_dielectric_const": value, "analysis_start_frame": init, "trajectory_frames": n,
                "scope": "diagnostic only" if smoke else "equilibrium dipole-fluctuation estimate"}
    else:
        params = dict(work_dir=str(run/"work"), save_dir=str(run/"analyze"),
                      solver_path=options["solver_path"], axis=FIELD["axis"])
        (run / "work" / "analyze").mkdir()
        amplitude = options["amplitude"]
        if amplitude is None and smoke:
            amplitude = 0.001
        if amplitude is None:
            rate, upper = FIELD["tuning_rate_V_A_fs"], FIELD["tuning_max_V_A"]
            tune = ef_dp.further_Additional(mol, **params, process="tuning", evalue=upper, tuning_rate=rate)
            tune_steps = round(upper/rate)
            tune.exec_dp(eq_step=tune_steps/1e6, time_step=1, thermo_freq=1000, dump_freq=1000,
                         ensemble_s="npt", **engine_args(options))
            amplitude = float(tune.tuning(tuning_plot=False))
            mol = tune.mol
        if not math.isfinite(amplitude) or amplitude <= 0:
            raise ValueError("Electric-field amplitude must be finite and positive.")
        steps = 200 if smoke else round(FIELD["cycles"]*1e15/FIELD["freq_Hz"])
        job = ef_dp.further_Additional(mol, **params, process="dp", evalue=amplitude, freq=FIELD["freq_Hz"])
        job.exec_dp(eq_step=steps/1e6, time_step=1, thermo_freq=10 if smoke else 1000,
                    dump_freq=10 if smoke else 1000, ensemble_s="npt", **engine_args(options))
        validate_model(job.mol, periodic=True)
        analyzer = job.log_reader()(log_file=str(run/"work"/job.log_file))
        axis_key = f"v_mu{FIELD['axis']}"
        frame = finite_table(analyzer.dfs[-1], ["Time", axis_key, "Volume"], min_rows=10).copy()
        if not (frame["Volume"] > 0).all():
            raise ValueError("Field trajectory includes a nonpositive volume.")
        frame["field_V_A"] = frame["Time"].map(lambda t: amplitude*math.cos(2*math.pi*FIELD["freq_Hz"]*t*1e-15))
        table = run/"analyze"/"field_trace.csv"
        frame.to_csv(table)
        chart = write_plot(frame, "Time", [axis_key], run/"analyze"/"dipole.png", "Dipole (e Å)",
                           f"{options['material']} {options['mode']} field response", "Time (fs)")
        roles.update(trace=table, plot=chart, cell=write_molecule(job.mol, run/"save"/"cell.json"))
        diag = {"amplitude_V_A": amplitude, "steps": steps, "scope": "finite response trace without loss fit"}
        if not smoke:
            usable = frame["Time"].iloc[len(frame)//2:]
            if (usable.iloc[-1]-usable.iloc[0])*FIELD["freq_Hz"]*1e-15 < 4:
                raise ValueError("The fit window does not contain enough complete field periods.")
            fitted = job.dipole_anal(props=optical, printout=False, save=False)
            finite_table(fitted, ["real part of permittivity", "imaginary part of permittivity",
                                  "loss tangent", "r2", "rmspe"], min_rows=1)
            result = run/"analyze"/"dielectric_fit.csv"
            fitted.to_csv(result, index=False)
            roles["fit"] = result
            diag["scope"] = "field response fit on second half of trajectory; check sign and linearity"
    summary = run/"analyze"/"dielectric.json"
    record_json(summary, diag)
    roles["diagnostics"] = summary
    return {"model": model_metadata(parent), **diag}, roles


if __name__ == "__main__":
    raise SystemExit(main(SPEC, execute))
