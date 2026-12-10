"""Plan AutoMD batches and explicitly launch the original stage scripts."""

import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys

from tutorial_common import (MATERIALS, artifact, checksum, main, positive, radonpy_source_identity,
                             read_molecule, record_json, safe_file, specification, validate_model)

STAGES = ["0_qm", "1_eq", "2_rst_eq", "3_tc", "4_tg", "5_sp", "6_ef_dp"]
SPEC = specification("A01", __doc__, "PS", {
    "batch": {"smoke": {"scope": "validate real AutoMD stage names and write an ordered plan"},
              "scientific": {"scope": "launch original stage scripts with an explicit production opt-in"}},
}, backend="automd", extra={
    "automd_dir": dict(default=None, type=str, help="Directory containing original AutoMD scripts"),
    "backend": dict(default="lammps", choices=("lammps", "gromacs")),
    "all_materials": dict(default=False, action="store_true"),
    "launch": dict(default=False, action="store_true", help="Opt in to long research runs"),
    "omp": dict(default=1, type=int), "mpi": dict(default=1, type=int), "gpu": dict(default=0, type=int),
    "memory": dict(default=1000, type=int), "tddft": dict(default=False, action="store_true"),
    "resume_from": dict(default=None, type=str, help="Previous scientific run's work/<DBID> directory"),
})


def csv_record(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if len(rows) != 1 or not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError(f"Expected one AutoMD DBID row in {path.name}.")
    return rows[0]


def flag(path, key):
    value = csv_record(path).get(key, "").lower()
    if value not in ("true", "false"):
        raise ValueError(f"Invalid or missing AutoMD flag {key}.")
    return value == "true"


def file_signatures(root, paths):
    result = {}
    for name in paths:
        path = safe_file(root, name)
        result[name] = dict(size=path.stat().st_size, sha256=checksum(path))
    return result


def eq_checkpoint(db, material, backend, *, inspect):
    from radonpy.sim.preset import eq

    csv_paths = [name for name in ("analyze/results.csv", "analyze/input_data.csv", "input_data.csv")
                 if (db / name).exists()]
    if not csv_paths:
        raise ValueError("Missing the CSV consumed by 2_rst_eq.py.")
    records = [csv_record(safe_file(db, name)) for name in csv_paths]
    for row in records:
        if (row.get("DBID") != db.name or row.get("monomer_ID") != material
                or row.get("smiles_list") != MATERIALS[material]["repeat"] or row.get("ter_ID_1") != "CH3"):
            raise ValueError("AutoMD checkpoint CSV does not match the DBID or material recipe.")
        for key in ("temp", "press"):
            positive(float(row[key]), f"AutoMD {key}")
        if positive(float(row.get("copoly_ratio_list", "nan")), "AutoMD homopolymer ratio") != 1.0:
            raise ValueError("AutoMD checkpoint composition does not match the homopolymer plan.")
    result_name, row = csv_paths[0], records[0]
    if row.get("check_eq", "").lower() not in ("true", "false"):
        raise ValueError("AutoMD checkpoint has no valid equilibrium gate.")
    if row["check_eq"].lower() == "true" and result_name != "analyze/results.csv":
        raise ValueError("An AutoMD checkpoint needs results.csv to attest to a passed equilibrium gate.")
    if (backend == "lammps" and result_name == "analyze/results.csv"
            and row.get("do_TC", "").lower() not in ("true", "false")):
        raise ValueError("AutoMD LAMMPS results have no valid do_TC gate.")
    index = eq.get_final_idx(str(db))
    snapshot = eq.get_final_json([str(db / "analyze"), str(db)])
    if index < 3 or snapshot is None or Path(snapshot).name != f"eq{index}_last.json":
        raise ValueError("The latest equilibrium snapshot must be a matching eqN_last.json from completed EQ.")
    snap_name = Path(snapshot).relative_to(db).as_posix()
    prefix = f"eq{index}"
    log = prefix + (".log.gmx.json" if backend == "gromacs" else ".log")
    names = [*csv_paths, snap_name, log, f"{prefix}.xtc", "eq1.pdb",
             f"{prefix}.data" + (".json" if backend == "gromacs" else ""), f"{prefix}_last.data"]
    files = file_signatures(db, names)
    if inspect:
        validate_checkpoint_files(db, snap_name, prefix, backend)
    return files


def validate_checkpoint_files(db, snapshot, prefix, backend):
    import mdtraj
    import numpy as np
    from radonpy.sim.md_wrapper import MD_analyzer

    mol = read_molecule(safe_file(db, snapshot))
    validate_model(mol, periodic=True)
    pdb = safe_file(db, "eq1.pdb")
    trajectory = safe_file(db, f"{prefix}.xtc")
    frame = mdtraj.load_frame(str(trajectory), 0, top=str(pdb))
    if frame.n_atoms != mol.GetNumAtoms() or not np.isfinite(frame.xyz).all():
        raise ValueError("AutoMD checkpoint trajectory disagrees with its molecular snapshot.")
    analyzer = MD_analyzer(md_analyzer=backend, log_file=str(db / f"{prefix}.log"),
                           dat_file=str(db / f"{prefix}.data"), pdb_file=str(pdb),
                           traj_file=str(trajectory))
    if not analyzer.dfs or analyzer.dfs[-1].empty:
        raise ValueError("AutoMD checkpoint has no parseable equilibrium log.")
    analyzer.get_partial_charges()
    if len(analyzer.charges) != mol.GetNumAtoms() or not np.isfinite(analyzer.charges).all():
        raise ValueError("AutoMD topology disagrees with the saved molecular snapshot.")
    data_files = [f"{prefix}_last.data"]
    if backend == "gromacs":
        if read_molecule(safe_file(db, f"{prefix}.data.json")).GetNumAtoms() != mol.GetNumAtoms():
            raise ValueError("GROMACS input topology disagrees with the final snapshot.")
    else:
        data_files.append(f"{prefix}.data")
    for name in data_files:
        with safe_file(db, name).open(encoding="utf-8") as stream:
            counts = [line.split()[0] for line in stream if line.strip().endswith(" atoms")]
        if counts != [str(mol.GetNumAtoms())]:
            raise ValueError(f"AutoMD topology atom count disagrees in {name}.")


def no_links(root):
    for path in (root, *root.rglob("*")):
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
            raise ValueError("Symbolic links and junctions are forbidden in a copied AutoMD DBID.")


def resume_source(options):
    supplied = Path(options["resume_from"]).expanduser().absolute()
    previous = supplied.resolve()
    if supplied != previous or previous.parent.name != "work" or not previous.is_dir():
        raise ValueError("Pass the original AutoMD work/<DBID> directory without path aliases.")
    no_links(previous)
    root = previous.parent.parent
    path = safe_file(root, "run_manifest.json")
    manifest = json_load(path)
    material, backend = options["material"], options["backend"]
    recipe = MATERIALS[material]
    if (manifest.get("schema_version") != 1 or manifest.get("tutorial_id") != "A01"
            or manifest.get("stage") != "batch" or manifest.get("mode") != "scientific"
            or manifest.get("material") != material or manifest.get("run_id") != root.name
            or previous.name != f"{material}-{root.name}"
            or manifest.get("settings", {}).get("selected", {}).get("backend") != backend
            or manifest.get("radonpy") != (options.get("_radonpy") or radonpy_source_identity())
            or any(manifest.get("model", {}).get(key) != value for key, value in recipe.items())
            or manifest.get("status") not in ("complete", "failed")):
        raise ValueError("Resume requires the exact A01 scientific DBID, material, backend and source identity.")
    batch = json_load(artifact((root, manifest), "batch"))
    matching = [entry for entry in batch["materials"] if entry["material"] == material]
    if len(matching) != 1 or batch.get("launched") is not True:
        raise ValueError("AutoMD has no unique launched material record.")
    entry = matching[0]
    if entry["plan"] != f"{material}_plan.json":
        raise ValueError("AutoMD plan does not match the material.")
    plan_path = safe_file(root, f"analyze/{entry['plan']}")
    plan = json_load(plan_path)["environment"]
    expected = dict(RadonPy_DBID=previous.name, RadonPy_Monomer_ID=material, RadonPy_TER_ID="CH3",
                    RadonPy_SMILES=recipe["repeat"], RadonPy_SMILES_TER=recipe["terminus"],
                    RadonPy_MD_Solver=backend)
    if any(plan.get(key) != value for key, value in expected.items()):
        raise ValueError("AutoMD environment plan does not identify this material/backend/DBID.")
    if entry.get("plan_sha256") not in (None, checksum(plan_path)):
        raise ValueError("AutoMD plan checksum mismatch.")
    stages = entry["stages"]
    if not any(stage["stage"] in ("1_eq", "2_rst_eq") and stage.get("exit") == 0
               and stage.get("valid", True) is True for stage in stages) and not entry.get("resume"):
        raise ValueError("AutoMD batch does not record completed equilibrium.")
    if manifest["status"] == "failed":
        if (entry.get("failed_stage") not in ("3_tc", "4_tg", "5_sp", "6_ef_dp", "equilibrium_gate")
                or not entry.get("checkpoint") or not entry.get("plan_sha256")):
            raise ValueError("Failed AutoMD run lacks verified EQ and downstream failure evidence.")
    files = eq_checkpoint(previous, material, backend, inspect=True)
    if entry.get("checkpoint") and entry["checkpoint"] != files:
        raise ValueError("AutoMD checkpoint files no longer match their recorded hashes.")
    return previous, dict(run_id=root.name, manifest_sha256=checksum(path), old_dbid=previous.name,
                          radonpy=manifest["radonpy"], files=files)


def copy_resume(previous, target, lineage):
    shutil.copytree(previous, target)
    no_links(target)
    if file_signatures(target, lineage["files"]) != lineage["files"]:
        raise ValueError("AutoMD checkpoint changed during copy.")
    rewritten = {}
    for name in ("analyze/results.csv", "analyze/input_data.csv", "input_data.csv"):
        path = target / name
        if not path.exists():
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = list(reader)
        if len(rows) != 1 or rows[0].get("DBID") != previous.name:
            raise ValueError(f"Copied {name} has an inconsistent DBID.")
        rows[0]["DBID"] = target.name
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        rewritten[name] = checksum(path)
    return dict(lineage, new_dbid=target.name, rewritten_csv_sha256=rewritten,
                rewrite_reason="Identify the new DBID without changing physical values.")


def execute(options, run, parent):
    if not options["automd_dir"]:
        raise ValueError("Set --automd-dir to the directory containing the original AutoMD stages.")
    source = Path(options["automd_dir"]).resolve()
    for stage in STAGES:
        if not (source/(stage+".py")).is_file():
            raise ValueError(f"Missing AutoMD source {stage}.py.")
    if options["launch"] and options["mode"] != "scientific":
        raise ValueError("Original AutoMD calculations require --mode scientific --launch.")
    work = run / "work"
    previous = None
    if options["resume_from"]:
        if not options["launch"] or options["all_materials"]:
            raise ValueError("Resume requires a single material and --mode scientific --launch.")
        previous, lineage = resume_source(options)
    selected = list(MATERIALS) if options["all_materials"] else [options["material"]]
    records, failures = [], []
    summary = run / "analyze" / "batch.json"
    batch = dict(materials=records, failures=failures, launched=options["launch"], status="running")
    try:
        run_batch(options, run, work, source, selected, records, failures, previous,
                  lineage if previous else None)
        if failures:
            raise ValueError("Batch failures: " + "; ".join(failures))
        batch["status"] = "complete"
    except KeyboardInterrupt:
        batch["status"] = "interrupted"
        raise
    except Exception:
        batch["status"] = "failed"
        raise
    finally:
        record_json(summary, batch)
    diagnostics = {"scope": "original AutoMD stages" if options["launch"] else "plan validated without engines",
                   "model": {"charge_method": "RESP"}}
    if previous:
        diagnostics["resume"] = records[0]["resume"]
    return diagnostics, {"batch": summary}


def run_batch(options, run, work, source, selected, records, failures, previous, lineage):
    for material in selected:
        recipe = MATERIALS[material]
        dbid = material + "-" + run.name
        scripts = [stage for stage in STAGES
                   if options["backend"] == "lammps" or stage not in ("3_tc", "6_ef_dp")]
        scratch = work / (dbid + "-scratch")
        templates = work / (dbid + "-templates")
        scratch.mkdir()
        templates.mkdir()
        env = {key: value for key, value in os.environ.items() if not key.startswith("RadonPy_")}
        settings = {
            "RadonPy_DBID": dbid, "RadonPy_SMILES": recipe["repeat"],
            "RadonPy_Monomer_ID": material, "RadonPy_TER_ID": "CH3",
            "RadonPy_SMILES_TER": recipe["terminus"], "RadonPy_Do_Ter": "True",
            "RadonPy_Monomer_Dir": templates.name, "RadonPy_Ter_Dir": templates.name,
            "RadonPy_TMP_Dir": scratch.name, "RadonPy_OMP": str(options["omp"]),
            "RadonPy_MPI": str(options["mpi"]), "RadonPy_GPU": str(options["gpu"]),
            "RadonPy_OMP_Psi4": str(options["omp"]), "RadonPy_MEM_Psi4": str(options["memory"]),
            "RadonPy_Do_TDDFT": str(options["tddft"]), "RadonPy_MD_Solver": options["backend"],
        }
        if options["backend"] == "gromacs":
            settings.update(RadonPy_Interaction_Profile="portable", RadonPy_Barostat="C-rescale")
        env.update(settings)
        proposal = run / "analyze" / (material + "_plan.json")
        omitted = [{"stage": stage, "status": "skipped: backend restriction"}
                   for stage in STAGES if stage not in scripts]
        if previous:
            omitted.extend({"stage": stage, "status": "skipped: copied EQ state"} for stage in scripts[:2])
            scripts = scripts[2:]
        record_json(proposal, {"environment": settings, "stages": scripts,
                               "ordering": "EQ restart only when check_eq fails"})
        entry = dict(material=material, plan=proposal.name, plan_sha256=checksum(proposal), stages=omitted)
        records.append(entry)
        if previous:
            entry["resume"] = copy_resume(previous, work / dbid, lineage)
            entry["resume"]["stages"] = entry["stages"]
            entry["checkpoint"] = eq_checkpoint(work / dbid, material, options["backend"], inspect=False)
        if not options["launch"]:
            continue
        analysis = work / dbid / "analyze"
        result = analysis / "results.csv"
        for stage in scripts:
            if stage == "2_rst_eq" and result.is_file() and flag(result, "check_eq"):
                entry["stages"].append({"stage": stage, "status": "skipped: already passes check_eq"})
                continue
            if stage[:1] in "3456" and (not result.is_file() or not flag(result, "check_eq")):
                entry["failed_stage"] = "equilibrium_gate"
                failures.append(f"{material}: equilibrium gate failed")
                break
            if stage == "3_tc" and not flag(result, "do_TC"):
                entry["stages"].append({"stage": stage, "status": "skipped: do_TC is false"})
                continue
            previous_result = checksum(result) if result.is_file() else None
            command = [sys.executable, str(source / (stage + ".py"))]
            stage_record = dict(stage=stage, status="running")
            entry["stages"].append(stage_record)
            entry["failed_stage"] = stage
            with (work/(material+"-"+stage+".log")).open("w", encoding="utf-8") as stream:
                process = subprocess.run(command, env=env, cwd=work, shell=False,
                                         stdout=stream, stderr=subprocess.STDOUT)
            stage_record.update(exit=process.returncode, status="exited")
            valid = process.returncode == 0
            if stage == "0_qm":
                expected = (analysis / ("monomer_" + material + ".json"), analysis / "ter_CH3.json")
                valid = valid and all(path.is_file() for path in expected)
                if valid:
                    for path in expected:
                        shutil.copy2(path, templates / path.name)
            elif stage == "3_tc":
                valid = valid and result.exists() and checksum(result) != previous_result and flag(result, "check_tc")
            else:
                valid = valid and result.is_file() and checksum(result) != previous_result
            stage_record["valid"] = valid
            if not valid:
                failures.append(f"{material}: {stage} did not produce its expected completion signal")
                break
            if stage in ("1_eq", "2_rst_eq"):
                entry["checkpoint"] = eq_checkpoint(work / dbid, material, options["backend"], inspect=False)
            elif "checkpoint" in entry:
                entry["checkpoint"] = file_signatures(work / dbid, entry["checkpoint"])
            entry.pop("failed_stage", None)


def json_load(path):
    import json
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main(SPEC, execute))
