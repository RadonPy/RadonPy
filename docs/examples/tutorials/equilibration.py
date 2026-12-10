"""Prepare GAFF2_mod cells and perform LAMMPS equilibration."""

import math
from tutorial_common import (EQ_PRESSURE_RATIOS, EQ_STAGES, artifact, engine_args,
                             finite_table, main, make_cell, record_json, runtime_options,
                             specification, state_from, validate_model, write_molecule, write_plot)


PACKING_STEPS = 2020000
RESEARCH = dict(packing_steps=PACKING_STEPS, f_density=0.8, max_temp=600, max_press=50000,
                step_list=EQ_STAGES, press_ratio=EQ_PRESSURE_RATIOS, time_step=1.0, eq_step=5,
                analysis_init=2000)
SHORT = dict(minimize="cg", nvt_steps=100, npt_steps=100, time_step=0.5, output_every=10)
SPEC = specification("S02", __doc__, "PS", {
    "equilibrate": {"smoke": SHORT, "scientific": RESEARCH},
    "additional": {"smoke": {"npt_steps": 200, "output_every": 10},
                   "scientific": {"eq_step": 5, "analysis_init": 2000}},
    "properties": {"smoke": {"columns": ["Temp", "Density", "PotEng"]},
                   "scientific": {"do_traj": True, "analysis_init": 2000}},
}, backend="lammps", inputs={
    "equilibrate": {"scientific": "S01"},
    "additional": {"smoke": "S02", "scientific": "S02"},
    "properties": {"smoke": "S02", "scientific": "S02"},
}, extra={**runtime_options("lammps"),
          "analysis_init": dict(default=None, type=int, help="Equilibrium analysis record offset")})


def finite_summary(values, required=()):
    result = {key: float(value) for key, value in values.items()
              if value is not None and isinstance(value, (int, float)) and math.isfinite(value)}
    if not result or any(key not in result for key in required):
        raise ValueError(f"Analysis did not provide finite {', '.join(required)} results.")
    return result


def properties(analyzer, options, run, basename="equilibrium"):
    n = len(analyzer.dfs[-1])
    init = options["analysis_init"] if options["analysis_init"] is not None else 2000
    if n <= init + 25:
        raise ValueError("Equilibrium analysis window is too short. Inspect sampling and --analysis-init.")
    width = min(2000, (n-init)//2)
    output = run / "analyze"
    values = analyzer.get_all_prop(temp=300, press=1, init=init, last=None, width=width,
                                   f_width=width, do_traj=True, save=True, save_name=str(output))
    props = finite_summary(values, required=("density",))
    eq = bool(analyzer.check_eq())
    path = output / (basename + ".json")
    record_json(path, {"properties": props, "unavailable": sorted(set(values)-props.keys()),
                       "check_eq": eq, "analysis_init": init, "analysis_width": width})
    return path, eq, props["density"]


def thermo_diagnostic(analyzer, run, options):
    thermo = analyzer.dfs[-1]
    frame = finite_table(thermo, ["Time", "Temp", "Density", "PotEng"], min_rows=5)
    table = run / "analyze" / "thermo.csv"
    frame.to_csv(table)
    chart = write_plot(frame, "Time", ["Density"], run / "analyze" / "density.png", "Density (g/cm³)",
                       f"{options['material']} {options['mode']} density", "Time (fs)")
    return {"thermo": table, "plot": chart}, float(frame["Density"].mean())


def model_metadata(parent):
    return {key: value for key, value in parent[1]["model"].items()
            if key not in ("repeat", "terminus", "smoke_dp", "stereochemistry")}


def short_workflow(mol, options, stage, profile=None, backend="lammps"):
    from radonpy.sim import md
    setup = md.MD(mol=mol, log_file="eq3.log", dat_file="eq3.data",
                  dump_file="eq3.dump", xtc_file="eq3.xtc", thermo_freq=10, dump_freq=10,
                  set_init_velocity=300.0, interaction_profile=profile, log_append=False)
    if stage != "additional":
        setup.add_min(min_style="cg", maxiter=500, maxeval=5000)
        setup.add_md("nvt", 100, time_step=0.5, t_start=300, t_stop=300)
    pressure = dict(barostat="C-rescale", compressibility=4.5e-5) if backend == "gromacs" else {}
    setup.add_md("npt", 200 if stage == "additional" else 100, time_step=0.5,
                 t_start=300, t_stop=300, p_start=1, p_stop=1, **pressure)
    return setup


def analyze_parent(parent, options, run, backend="lammps"):
    from radonpy.sim.md_wrapper import MD_analyzer
    state_from(parent, require_quality=False, backend=backend)
    log = str(artifact(parent, "thermo_log"))
    kwargs = dict(log_file=log.removesuffix(".gmx.json") if backend == "gromacs" else log)
    if options["mode"] == "scientific":
        kwargs.update(traj_file=str(artifact(parent, "trajectory")),
                      pdb_file=str(artifact(parent, "pdb")), dat_file=str(artifact(parent, "topology")))
        roles = {}
        analyzer = MD_analyzer(md_analyzer=backend, **kwargs)
        table, eq, density = properties(analyzer, options, run)
        roles["properties"] = table
    else:
        analyzer = MD_analyzer(md_analyzer=backend, **kwargs)
        roles, density = thermo_diagnostic(analyzer, run, options)
        eq = False
    return {"model": model_metadata(parent), "check_eq": eq, "density_g_cm3": density,
            "scope": "analysis of upstream production files"}, roles


def execute(options, run, parent):
    from radonpy.core import utils
    from radonpy.sim import lammps
    from radonpy.sim.preset import eq
    stage = options["stage"]
    if stage == "properties":
        return analyze_parent(parent, options, run)
    work = run / "work"
    if stage == "additional":
        mol = state_from(parent, require_quality=False, backend="lammps")
        model = model_metadata(parent)
    else:
        mol, model = make_cell(options, parent)
    if options["mode"] == "smoke":
        engine = lammps.LAMMPS(work_dir=str(work), solver_path=options["solver_path"])
        workflow = short_workflow(mol, options, stage)
        engine.make_dat(mol, file_name=workflow.dat_file)
        result = engine.run(workflow, mol=mol, **engine_args(options))
        pdb = work / "eq3.pdb"
        utils.MolToPDBFile(result, str(pdb))
        log, traj, dump, top = (work / name for name in (workflow.log_file, workflow.xtc_file,
                                                         workflow.dump_file, workflow.dat_file))
        roles, density = thermo_diagnostic(lammps.Analyze(log_file=str(log)), run, options)
        eq_ok = False
        version = engine.get_version()
    else:
        preset_type = eq.Additional if stage == "additional" else eq.EQ21step
        job = preset_type(mol, work_dir=str(work), save_dir=str(run / "save"),
                          solver_path=options["solver_path"], **({"idx": 3} if stage == "additional" else {}))
        schedule = {"eq_step": 5, "temp": 300, "press": 1, **engine_args(options)}
        if stage != "additional":
            schedule.update({key: RESEARCH[key] for key in ("f_density", "max_temp", "max_press",
                                                             "step_list", "press_ratio", "time_step")})
        result = job.exec(**schedule)
        table, eq_ok, density = properties(job.analyze(), options, run)
        roles = {"properties": table}
        log, traj, dump, top, pdb = (work / name for name in (job.log_file, job.xtc_file,
                                                               job.dump_file, job.dat_file, job.pdb_file))
        version = job.get_solver().get_version()
    validate_model(result, model["chains"], periodic=True)
    roles.update(cell=write_molecule(result, run / "save" / "cell.json"), thermo_log=log,
                 trajectory=traj, dump=dump, topology=top, pdb=pdb)
    return {"model": model, "check_eq": eq_ok, "density_g_cm3": density,
            "engine_version": str(version), "scope": "short thermo diagnostic" if options["mode"] == "smoke"
            else "equilibrium production and property analysis"}, roles


if __name__ == "__main__":
    raise SystemExit(main(SPEC, execute))
