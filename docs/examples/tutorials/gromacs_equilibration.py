"""Run supported GROMACS stages and save compatible production artifacts."""

from pathlib import Path
import json
from equilibration import analyze_parent, model_metadata, properties, short_workflow, thermo_diagnostic
from tutorial_common import (EQ_PRESSURE_RATIOS, EQ_STAGES, engine_args, main, make_cell,
                             read_molecule, runtime_options, specification, state_from,
                             validate_model, write_molecule)

GROMACS_RESEARCH = {"preparation_nvt": 200000, "preparation_npt": 200000, "step_list": EQ_STAGES,
                     "press_ratio": EQ_PRESSURE_RATIOS, "max_press_atm": 50000,
                     "time_step_fs": 1.0, "sampling_steps": 5000000, "barostat": "C-rescale"}
SPEC = specification("G01", __doc__, "PE", {
    "equilibrate": {"smoke": {"nvt_steps": 100, "npt_steps": 100, "output_every": 10},
                    "scientific": GROMACS_RESEARCH},
    "additional": {"smoke": {"npt_steps": 200, "output_every": 10}, "scientific": {"eq_step": 5}},
    "properties": {"smoke": {"scope": "thermo"}, "scientific": {"do_traj": True}},
    "resume": {"smoke": {"scope": "native checkpoint resume"}, "scientific": {"scope": "native checkpoint resume"}},
}, backend="gromacs", inputs={
    "equilibrate": {"scientific": "S01"},
    "additional": {"smoke": "G01", "scientific": "G01"},
    "properties": {"smoke": "G01", "scientific": "G01"},
}, extra={**runtime_options("gromacs"),
          "analysis_init": dict(default=None, type=int, help="Equilibrium analysis record offset"),
          "resume_dir": dict(default=None, type=str, help="Exact original work directory for a native resume"),
          "resume_manifest": dict(default="eq3_input.json", help="Original manifest basename"),
          "confirm_resume": dict(default=False, action="store_true", help="Allow native files in the original run to be updated")})


def resume_native(engine, options, run):
    from radonpy.sim import md
    if not options["confirm_resume"] or not options["resume_dir"]:
        raise ValueError("Resume requires --resume-dir and --confirm-resume.")
    work = Path(options["resume_dir"]).resolve()
    user_manifest = Path(options["resume_manifest"])
    if user_manifest.name != str(user_manifest):
        raise ValueError("Supply a manifest basename inside the original work directory.")
    source = work / user_manifest
    data = json.loads(source.read_text(encoding="utf-8"))
    snapshot = Path(data["molecule"]).resolve()
    if Path(data["work_dir"]).resolve() != work or not snapshot.is_relative_to(work):
        raise ValueError("This run must be resumed at its original manifest and molecule paths.")
    tutorial = json.loads((work.parent / "run_manifest.json").read_text(encoding="utf-8"))
    if (tutorial["tutorial_id"] != "G01" or tutorial["material"] != options["material"]
            or tutorial["mode"] != options["mode"]):
        raise ValueError("The original tutorial run must match material and mode.")
    model = read_molecule(snapshot)
    config = md.MD(**data["options"])
    engine.work_dir = str(work)
    result = engine.run(config, mol=model, input_file=str(source), resume=True, **engine_args(options))
    validate_model(result, periodic=True)
    return {"scope": "native resume from original snapshot and manifest", "check_eq": False,
            "model": {"charge_method": tutorial["model"].get("charge_method", "unrecorded")}}, {
        "cell": write_molecule(result, run / "save" / "resumed.json")
    }


def execute(options, run, parent):
    from radonpy.core import utils
    from radonpy.sim import gromacs, md
    from radonpy.sim.md_wrapper import MD_solver
    from radonpy.sim.preset import eq
    import math
    stage = options["stage"]
    work = run / "work"
    engine = MD_solver(md_solver="gromacs", work_dir=str(work), solver_path=options["solver_path"])
    if stage == "resume":
        return resume_native(engine, options, run)
    if stage == "properties":
        return analyze_parent(parent, options, run, backend="gromacs")
    if stage == "additional":
        mol = state_from(parent, require_quality=False, backend="gromacs")
        model = model_metadata(parent)
    else:
        mol, model = make_cell(options, parent)
    gromacs.validate_molecule(mol)
    if min(mol.cell.dx, mol.cell.dy, mol.cell.dz) <= 24:
        raise ValueError("Initial box edges must exceed twice the 12 Å cutoff.")
    model["interaction_profile"] = "portable"
    if options["mode"] == "smoke":
        config = short_workflow(mol, options, stage, profile="portable", backend="gromacs")
        result = engine.run(config, mol=mol, input_file="eq3_input.json", **engine_args(options))
    else:
        args = dict(barostat="C-rescale", compressibility=4.5e-5)
        if stage != "additional":
            prep = md.MD(mol=mol, dat_file="prepare.data", outstr="prepare_final", write_data="prepare_last.data",
                         log_file="prepare.log", set_init_velocity=300.0, interaction_profile="portable")
            prep.add_min(min_style="cg", maxiter=5000)
            prep.add_md("nvt", 200000, time_step=1.0, t_start=300, t_stop=300)
            prep.add_md("npt", 200000, time_step=1.0, t_start=300, t_stop=300, p_start=1, p_stop=1, **args)
            mol = engine.run(prep, mol=mol, input_file="prepare_input.json", **engine_args(options))
            job = eq.EQ21step(mol, work_dir=str(work), solver="gromacs", interaction_profile="portable")
            cycles = job.eq21step(step_list=EQ_STAGES, press_ratio=EQ_PRESSURE_RATIOS,
                                  max_temp=600, max_press=50000, temp=300, press=1,
                                  time_step=1.0, set_init_velocity=True, **args)
            mol = engine.run(cycles, mol=mol, input_file="eq2_input.json", **engine_args(options))
        job = eq.Additional(mol, idx=3, work_dir=str(work), solver="gromacs", interaction_profile="portable")
        config = job.sampling(temp=300, press=1, step=5000000, **args)
        result = engine.run(config, mol=mol, input_file="eq3_input.json", **engine_args(options))
    validate_model(result, model["chains"], periodic=True)
    if min(result.cell.dx, result.cell.dy, result.cell.dz) <= 2*config.cutoff_out:
        raise ValueError("Final box is too small for the production cutoff.")
    pdb = work / "eq3.pdb"
    utils.MolToPDBFile(result, str(pdb))
    log, xtc, top = work / (config.log_file + ".gmx.json"), work / config.xtc_file, work / config.write_data
    analyzer = gromacs.Analyze(log_file=str(work / config.log_file), traj_file=str(xtc),
                               pdb_file=str(pdb), dat_file=str(top))
    if options["mode"] == "scientific":
        table, eq_ok, density = properties(analyzer, options, run)
        roles = {"properties": table}
    else:
        roles, density = thermo_diagnostic(analyzer, run, options)
        eq_ok = False
    native = sorted(work.glob("eq3_input.json.gmx/stage_*/run.edr"))
    checkpoints = sorted(work.glob("eq3_input.json.gmx/stage_*/run.cpt"))
    if not native or not math.isfinite(density):
        raise ValueError("Missing GROMACS energy records or invalid density.")
    if checkpoints:
        roles["native_checkpoint"] = checkpoints[-1]
    roles.update(cell=write_molecule(result, run / "save" / "cell.json"), thermo_log=log,
                 trajectory=xtc, topology=top, pdb=pdb, native_manifest=work / "eq3_input.json",
                 native_energy=native[-1])
    version = engine.get_version()
    return {"model": model, "check_eq": eq_ok, "density_g_cm3": density,
            "engine_version": next(line.strip() for line in version.splitlines() if "GROMACS version:" in line)}, roles


if __name__ == "__main__":
    raise SystemExit(main(SPEC, execute))
