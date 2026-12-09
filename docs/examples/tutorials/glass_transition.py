"""Run a short cooling schedule or a full step-wise glass-transition workflow."""

from equilibration import finite_summary, model_metadata
from tutorial_common import (TG_WINDOWS, engine_args, finite_table, main, make_cell,
                             record_json, runtime_options, specification, state_from,
                             validate_model, write_molecule, write_plot)

SHORT_TG = {"max_temp": 320, "min_temp": 300, "interval_temp": 10, "cooling_rate": 100,
            "time_step": 1.0, "output_every": 10}
PRODUCTION_TG = dict(TG_WINDOWS, time_step_fs=1.0, equilibration_steps=500000,
                     density_search_max_rounds=10)
SPEC = specification("S04", __doc__, "PMMA", {
    "tg": {"smoke": SHORT_TG, "scientific": PRODUCTION_TG},
}, backend="lammps", inputs={"tg": {"smoke": "S02", "scientific": "S02"}}, extra=runtime_options("lammps"))


def run_tg(options, run, parent, backend):
    import pandas as pd
    from radonpy.sim.preset import tg
    if parent:
        mol = state_from(parent, backend=backend)
        model = model_metadata(parent)
    else:
        mol, model = make_cell(options)
    gmx = backend == "gromacs"
    args = dict(barostat="C-rescale", compressibility=4.5e-5) if gmx else {}
    job = tg.TGMD(mol, work_dir=str(run/"work"), save_dir=str(run/"save"),
                  solver=backend, interaction_profile="portable" if gmx else None,
                  solver_path=options["solver_path"], no_traj=True)
    if options["mode"] == "smoke":
        driver = job.get_solver()
        config = job.step_wise(max_temp=SHORT_TG["max_temp"], min_temp=SHORT_TG["min_temp"],
                               interval_temp=SHORT_TG["interval_temp"], cooling_rate=SHORT_TG["cooling_rate"],
                               time_step=SHORT_TG["time_step"], **args)
        config.thermo_freq = SHORT_TG["output_every"]
        if parent is None:
            config.set_init_velocity = SHORT_TG["max_temp"]
        if not gmx:
            driver.make_dat(mol, file_name=config.dat_file)
        result = driver.run(config, mol=mol, input_file=job.in_file, **engine_args(options))
        scope = "short cooling-stage execution; no Tg fit"
        roles = {}
    else:
        result, values = job.exec(temp=300, **TG_WINDOWS, **args, **engine_args(options))
        fitted = finite_summary(values)
        if not any(key.lower().startswith("tg") and key.lower() in ("tg", "tg_temperature", "tg_value")
                   for key in fitted):
            raise ValueError("TGMD did not produce a finite Tg fit; inspect sampled domains and native logs.")
        fit = run / "analyze" / "tg_fit.json"
        record_json(fit, fitted)
        roles = {"fit": fit}
        scope = "density search, fixed equilibration, cooling and Tg fit"
    validate_model(result, model["chains"], periodic=True)
    log = job.analyze()
    trace = pd.concat([finite_table(block, ["Time", "Temp", "Density"], 2) for block in log.dfs],
                      ignore_index=True)
    table = run / "analyze" / "cooling.csv"
    trace.to_csv(table, index=False)
    chart = write_plot(trace, "Temp", ["Density"], run/"analyze"/"cooling.png", "Density (g/cm³)",
                       f"{options['material']} {options['mode']} cooling", "Temperature (K)")
    roles.update(cooling=table, plot=chart, cell=write_molecule(result, run/"save"/"cell.json"))
    return {"model": model, "scope": scope, "records": len(trace)}, roles


def execute(options, run, parent):
    return run_tg(options, run, parent, "lammps")


if __name__ == "__main__":
    raise SystemExit(main(SPEC, execute))
