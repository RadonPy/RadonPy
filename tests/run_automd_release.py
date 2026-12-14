"""Plan or verify the seven original AutoMD release scripts."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from tests.helpers.automd_contract import (
    EQ_ANALYSIS, GROMACS_EXCLUSIONS, INPUT, RESULTS, SP_FRAME_COLUMNS, STAGES, TOKEN,
    checkpoint, content, csv_result, effective_contract, equilibrium_files, field_settings,
    file_fingerprint, finite, flag, molecules, native_log, qm_ids, relative, require,
    safe_path, same_content, sha256, signatures, template_files,
)
from tests.helpers.automd_environment import EnvironmentError, environment_plan, require_environment, verify_engine_identity
from tests.helpers.process_control import CleanupError, run_tree, termination_as_interrupt
from tests.run_tests import identity

SCHEMA = 2
SUCCESS = "RELEASE_AUTOMD_PASS"
PENDING = "RELEASE_AUTOMD_NOT_PASSED"
RESOURCES = {
    "RadonPy_OMP", "RadonPy_MPI", "RadonPy_GPU", "RadonPy_OMP_Psi4", "RadonPy_MEM_Psi4",
    "RadonPy_Conf_MM_OMP", "RadonPy_Conf_MM_MPI", "RadonPy_Conf_MM_GPU", "RadonPy_Conf_MM_MP",
    "RadonPy_Conf_Psi4_OMP", "RadonPy_Conf_Psi4_MP",
}
MANAGED = {"RadonPy_DBID", "RadonPy_TMP_Dir", "RadonPy_Monomer_Dir", "RadonPy_Ter_Dir",
           "RadonPy_MD_Solver", "RadonPy_JSON_File", "RadonPy_Pickle_File"}
FRESH_PROPERTY_STAGES = ("4_tg", "5_sp", "6_ef_dp")


def now():
    return datetime.now(timezone.utc).isoformat()


def load_profiles(path, execute=False):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = data.get("profiles")
    ids = data.get("required_profile_ids")
    if (not isinstance(entries, list) or not entries or not all(isinstance(item, dict) for item in entries)
            or not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids)):
        raise ValueError("profiles and required_profile_ids must be nonempty lists")
    indexed = {}
    supported = set()
    for stage in STAGES:
        supported.update(re.findall(r"RadonPy_[A-Za-z0-9_]+", (ROOT/"AutoMD_scripts"/f"{stage}.py").read_text(encoding="utf-8")))
    for profile in entries:
        ident = profile.get("profile_id", "")
        if not isinstance(ident, str) or not TOKEN.fullmatch(ident) or ident in indexed:
            raise ValueError("Invalid or duplicate profile_id")
        backend = profile.get("backend")
        if backend not in ("lammps", "gromacs"):
            raise ValueError("backend must be lammps or gromacs")
        settings = profile.get("environment")
        if not isinstance(settings, dict) or not all(isinstance(v, str) and "\0" not in v for v in settings.values()):
            raise ValueError("environment values must be strings")
        if set(settings)-supported or set(settings) & MANAGED:
            raise ValueError("Unknown or runner-managed environment setting")
        for key in ("RadonPy_Monomer_ID", "RadonPy_SMILES", "RadonPy_TER_ID"):
            if not settings.get(key):
                raise ValueError(f"Missing {key}")
        monomers, termini = qm_ids(settings)
        smiles = settings["RadonPy_SMILES"].split(",")
        if (len(monomers) != len(smiles) or not all(s.strip() and s == s.strip() for s in smiles)
                or len(set(monomers)) != len(monomers) or len(set(termini)) != len(termini)
                or not all(TOKEN.fullmatch(item) for item in [*monomers, *termini])
                or ("RadonPy_TER_ID2" in settings) != ("RadonPy_SMILES_TER2" in settings)
                or ("RadonPy_SMILES_TER2" in settings and not settings["RadonPy_SMILES_TER2"].strip())
                or not settings.get("RadonPy_SMILES_TER", "*C").strip()):
            raise ValueError("Invalid or inconsistent monomer/terminus identity")
        if settings.get("RadonPy_Do_Ter") != "True" or settings.get("RadonPy_Do_TDDFT", "False") not in ("True", "False"):
            raise ValueError("Release templates require Do_Ter=True and a supported Do_TDDFT Boolean")
        if type(profile.get("approved")) is not bool or type(profile.get("always_restart", False)) is not bool:
            raise ValueError("approved and always_restart must be JSON booleans")
        for key in ("RadonPy_Del_Traj", "RadonPy_No_Traj", "RadonPy_Skip_Init_Analy"):
            if settings.get(key, "false").lower() != "false":
                raise ValueError(f"{key} must be false for this release profile")
        if any(key.endswith("_Force") and val.lower() != "false" for key, val in settings.items()):
            raise ValueError("Force flags cannot bypass release gates")
        if settings.get("RadonPy_EFDP_EField_Value", "auto") != "auto":
            raise ValueError("AutoMD supports the auto EField branch for release")
        field_settings(settings)
        resources = profile.get("resources", {})
        if not isinstance(resources, dict) or set(resources) != RESOURCES or any(type(n) is not int or n < 0 for n in resources.values()):
            raise ValueError("All resources must be explicitly set to nonnegative integers")
        if set(resources) & settings.keys() or resources["RadonPy_MEM_Psi4"] == 0 or resources["RadonPy_OMP_Psi4"] == 0:
            raise ValueError("Resource settings overlap or lack positive QM memory/threads")
        if not isinstance(profile.get("sp_mpi_ranks"), int) or profile["sp_mpi_ranks"] != 16:
            raise ValueError("Current 5_sp.py requires approval for its fixed 16 MPI ranks")
        timeout = profile.get("timeout_seconds", {})
        if not isinstance(timeout, dict) or set(timeout) != set(STAGES) or any(type(n) is not int or n <= 0 for n in timeout.values()):
            raise ValueError("All stages require positive timeout_seconds")
        artifacts = profile.get("artifacts", {})
        quantities = profile.get("quantities", {})
        if not isinstance(artifacts, dict) or not isinstance(quantities, dict):
            raise ValueError("Additional artifacts and quantities must be stage mappings")
        for key, patterns in artifacts.items():
            if key not in STAGES or not isinstance(patterns, list) or not patterns:
                raise ValueError("Expected a nonempty list of artifact patterns")
            for pattern in patterns:
                relative(pattern)
        for key, names in quantities.items():
            if key not in STAGES or not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
                raise ValueError("Expected a nonempty list of finite quantity names")
        if execute and profile.get("approved") is not True:
            raise ValueError(f"{ident} is a plan example and lacks release approval")
        indexed[ident] = profile
    if len(set(ids)) != len(ids) or set(ids) != indexed.keys():
        raise ValueError("Required profile set must match the explicitly configured profiles")
    return [indexed[key] for key in ids]


def plan(profile):
    env = dict(profile["environment"])
    env.update({key: str(value) for key, value in profile["resources"].items()})
    env.update(RadonPy_MD_Solver=profile["backend"], RadonPy_TMP_Dir="scratch",
               RadonPy_Monomer_Dir="templates", RadonPy_Ter_Dir="templates")
    if profile["backend"] == "gromacs":
        env.setdefault("RadonPy_Interaction_Profile", "portable")
        env.setdefault("RadonPy_Barostat", "C-rescale")
    stages = []
    for stage in STAGES:
        command = [sys.executable, str(ROOT/"AutoMD_scripts"/f"{stage}.py")]
        excluded = profile["backend"] == "gromacs" and stage in GROMACS_EXCLUSIONS
        artifacts, quantities = effective_contract(profile, stage)
        contract = {"artifacts": artifacts, "quantities": quantities, "process_logs": True}
        if stage == "2_rst_eq":
            contract["additional_md"] = equilibrium_files("N", profile["backend"])
            contract["reanalysis_only"] = [*EQ_ANALYSIS, "analyze/results_<timestamp>.csv (previous results backup)"]
        if stage == "5_sp":
            contract["reruns"] = "whole system and first min(31, fragments) isolated contributions"
        stages.append(dict(stage=stage, status="NOT_APPLICABLE_BACKEND" if excluded else "NOT_RUN",
                           command=command, timeout=profile["timeout_seconds"][stage], contract=contract))
    return {"profile_id": profile["profile_id"], "backend": profile["backend"], "profile": profile,
            "synthetic": False, "environment": env, "engine_resolution": environment_plan(profile), "stages": stages,
            "resources": profile["resources"], "sp_mpi_ranks": profile["sp_mpi_ranks"]}


def results_identity(row, dbid, previous=None):
    if row.get("DBID") != dbid:
        raise ValueError("results DBID does not match the current run")
    try:
        uuid.UUID(row["UUID"])
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        raise ValueError("Missing or invalid material UUID") from exc
    if previous and previous["UUID"] != row["UUID"]:
        raise ValueError("Material UUID changed between stages")


def verify_process(stage, process):
    if type(process.get("exit_code")) is not int or process["exit_code"] != 0:
        raise ValueError("Missing successful process exit")
    start, end = (datetime.fromisoformat(process[key]) for key in ("started", "finished"))
    if start.tzinfo is None or end.tzinfo is None or end < start:
        raise ValueError("Invalid process timestamps")
    logs = [process[key] for key in ("stdout_path", "stderr_path")]
    if logs[0] == logs[1] or not all(path.is_file() and not path.is_symlink() for path in logs):
        raise ValueError("Missing or reused process log")
    if stage == "0_qm":
        stdout = logs[0].read_text(encoding="utf-8", errors="replace")
        if not all(marker in stdout for marker in ("Normal termination of psi4 single point calculation",
                                                   "Normal termination of psi4 polarizability")):
            raise ValueError("Missing QM process completion evidence")
    return int(start.timestamp()*1e9), int(end.timestamp()*1e9)


def stage_inputs(profile, stage, db, previous):
    index = previous.get("eq_index", "N")
    patterns = effective_contract(profile, stage, index)[0]
    patterns.extend([RESULTS, *EQ_ANALYSIS])
    if stage == "2_rst_eq":
        patterns.extend([*equilibrium_files(index, profile["backend"]), "eq1.pdb", "analyze/results_*.csv"])
    elif stage == "5_sp":
        patterns.extend([*equilibrium_files(index, profile["backend"]),
                         f"sp_calc/sp_rerun_{index}_*.gmx/run.*"])
    elif stage == "6_ef_dp":
        patterns.extend(effective_contract(profile, stage, index)[0])
    return signatures(db, patterns)


def stage_analyses(saved, root, patterns):
    require(saved, patterns)
    for name in patterns:
        csv_result(root/name)


def reanalysis_evidence(db, before, current, process_window, native):
    old_native = {name: before[name] for name in native if name != RESULTS and name in before}
    if not same_content(old_native, {name: meta for name, meta in native.items() if name != RESULTS}):
        raise ValueError("Reanalysis changed the native checkpoint")
    backups = signatures(db, ["analyze/results_*.csv"])
    prior_results = before.get(RESULTS)
    backup = {name: meta for name, meta in backups.items() if prior_results and content(meta) == content(prior_results)
              and (name not in before or content(meta) != content(before[name]))}
    if not backup or not all(
        name not in before or content(current[name]) != content(before[name]) or
        process_window[0]-1_000_000_000 <= current[name]["mtime_ns"] <= process_window[1]+1_000_000_000
        and current[name]["mtime_ns"] != before[name]["mtime_ns"] for name in (*EQ_ANALYSIS, RESULTS)
    ):
        raise ValueError("No fresh reanalysis and original results backup")
    return backup


def require_fresh_property_input(profile, stage, row_before,
                                 index="N"):
    if stage not in FRESH_PROPERTY_STAGES:
        return

    if row_before is None:
        raise ValueError("Missing upstream results")

    _, quantities = effective_contract(
        dict(profile, quantities={}), stage, index
    )

    stale = sorted(set(quantities) & row_before.keys())

    if stale:
        raise ValueError(
            f"{stage}: pre-existing property results: "
            + ", ".join(stale)
        )


def verify_stage(profile, stage, db, dbid, previous, before, process):
    """Validate one stage using the same contract for local and manual runs."""
    process_window = verify_process(stage, process)
    backend = profile["backend"]
    env = profile["environment"]
    row_before = previous.get("row")
    index = previous.get("eq_index", "N")

    require_fresh_property_input(
        profile, stage, row_before, index
    )

    native, mol = {}, None
    if stage in ("1_eq", "2_rst_eq"):
        index, native, mol = checkpoint(db, backend)
    patterns, quantities = effective_contract(profile, stage, index)
    saved = signatures(db, [*patterns, RESULTS])
    artifacts = require(saved, patterns)
    kind = "EXECUTED"
    if stage == "0_qm":
        artifacts = require(saved, patterns, before)
        monomers, _ = qm_ids(env)
        for name in template_files(env):
            if name.endswith(".json"):
                molecules(db/name, charges=True)
        for name, smiles in zip(monomers, env["RadonPy_SMILES"].split(","), strict=True):
            row = csv_result(db/f"analyze/monomer_{name}_data.csv")
            if row.get("monomer_ID") != name or row.get("smiles") != smiles:
                raise ValueError("Monomer data does not match its identifier")
            finite(row, quantities)
            if float(row["mol_weight"]) <= 0 or float(row["vdw_volume"]) <= 0:
                raise ValueError("Monomer mass and volume must be positive")
        return {"artifacts": artifacts, "execution_kind": kind}, previous

    artifacts.update(require(saved, [RESULTS]))
    row = csv_result(db/RESULTS)
    results_identity(row, dbid, row_before)
    if row_before and not row_before.keys() <= row.keys():
        raise ValueError("Prior results fields disappeared")
    if stage not in ("1_eq", "2_rst_eq") and any(row[key] != row_before[key] for key in row_before
                                                if key.startswith(("thermal_conductivity", "TC_", "sp_", "tg", "ef_dp_"))
                                                and key not in quantities):
        raise ValueError("Prior computed quantities changed unexpectedly")
    finite(row, quantities)

    if stage in FRESH_PROPERTY_STAGES:
        require(saved, [RESULTS], before)

    equalized = flag(row, "check_eq")
    if stage != "1_eq" and not equalized:
        raise ValueError("Equilibration gate is still false")
    if stage in ("1_eq", "2_rst_eq"):
        if float(row["density"]) <= 0:
            raise ValueError("Density must be positive")
        if backend == "lammps":
            flag(row, "do_TC")
        stage_analyses(saved, db, EQ_ANALYSIS)
        analysis = csv_result(db/EQ_ANALYSIS[0])
        finite(analysis, ["density"])
        if not math.isclose(float(analysis["density"]), float(row["density"]), rel_tol=1e-12):
            raise ValueError("Equilibrium result disagrees with the analysis")
        if stage == "1_eq":
            results_identity(csv_result(db/INPUT), dbid, row)
            artifacts.update(require(saved, patterns, before))
        elif index > previous["eq_index"]:
            kind = "ADDITIONAL_MD"
            current_native = equilibrium_files(index, backend)
            artifacts.update(require(native, current_native, before))
        elif index == previous["eq_index"]:
            kind = "REANALYSIS_ONLY"
            artifacts.update(reanalysis_evidence(db, before, saved, process_window, native))
        else:
            raise ValueError("Equilibration checkpoint index went backwards")
        artifacts.update(native)
    else:
        # Results can be byte-identical after legitimate recomputation. The
        # native output must change, and its companion analysis must agree.
        artifacts.update(require(saved, [name for name in patterns if name != RESULTS and not name.endswith(".csv")], before))
        if stage == "3_tc":
            if not flag(row_before, "do_TC") or not flag(row, "check_tc"):
                raise ValueError("Thermal conductivity gate is false")
            native_log(db/"nemd_TC-MP_x.log")
            stage_analyses(saved, db, ["analyze/tc_prop_data.csv", "analyze/tc_conv_data.csv"])
            analysis = csv_result(db/"analyze/tc_prop_data.csv")
            minimum = effective_contract(dict(profile, quantities={}), stage, index)[1]
            finite(analysis, minimum)
            if not flag(csv_result(db/"analyze/tc_conv_data.csv"), "Tgrad_check"):
                raise ValueError("The temperature profile did not pass its gradient gate")
            if any(float(analysis[key]) != float(row[key]) for key in minimum):
                raise ValueError("Thermal conductivity results disagree with their analysis")
        elif stage == "4_tg":
            suffix = ".gmx.json" if backend == "gromacs" else ""
            native_log(db/f"md_tg/tg.log{suffix}", required_columns=("Temp", "Density"), minimum_frames=20)
        elif stage == "5_sp":
            count = min(previous["fragments"], 31)
            columns = [*SP_FRAME_COLUMNS, *(f"v_mol{i}_{key}_intra" for i in range(count)
                                            for key in ("evdw", "ecoul", "elong"))]
            if backend == "gromacs":
                native_log(db/f"sp_calc/sp_rerun_{index}.log.gmx.json", required_columns=columns)
                groups = ["total", *(f"mol{i}" for i in range(count))]
                for group in groups:
                    prefix = f"sp_calc/sp_rerun_{index}_{group}.gmx"
                    paths = [f"{prefix}/run.log", f"{prefix}/run.edr"]
                    evidence = require(signatures(db, paths), paths, before)

                    log_text = (db / paths[0]).read_text(
                        encoding="utf-8", errors="replace"
                    )

                    fatal_error = any(
                        line.strip().startswith((
                            "Fatal error:",
                            "Error in user input:"
                        ))
                        for line in log_text.splitlines()
                    )

                    if fatal_error or "Finished mdrun" not in log_text:
                        raise ValueError(
                            f"Incomplete or failed GROMACS rerun: {group}"
                        )

                    artifacts.update(evidence)
            else:
                native_log(db/f"sp_calc/sp_rerun_{index}.log", required_columns=columns)
        else:
            ghz, axes = field_settings(env)
            for axis in axes:
                field = float(row[f"ef_dp_efield_{int(ghz)}GHz_{axis}"])
                stem = f"ef_{ghz}GHz_{field}EF_{axis}"
                paths = [f"ef_{axis}_tuning.log", f"ef_{axis}_tuning_last.data", f"{stem}.log", f"{stem}_last.data"]
                artifacts.update(require(signatures(db, paths), paths, before))
                for name in paths[::2]:
                    native_log(db/name)
    state = {**previous, "row": row, "eq_index": index}
    if mol is not None:
        from rdkit import Chem
        state["fragments"] = len(Chem.GetMolFrags(mol))
    return {"artifacts": artifacts, "execution_kind": kind, "eq_index": index,
            "check_eq": equalized, "uuid": row["UUID"]}, state


class VerifiedStage(dict):
    """A stage produced by this process after validation, including manual validation."""


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8")
    temporary.replace(path)


def checkpoint_path(profile, dbid):
    return f"{profile['profile_id']}/checkpoints/after_stage_1/{dbid}"


def store_checkpoint(out, profile, db, record, source, scripts):
    destination = out/checkpoint_path(profile, db.name)
    destination.parent.parent.mkdir(parents=True, exist_ok=True)
    first, second = record["stages"][:2]
    originals = {**first["artifacts"], **second["artifacts"]}
    i = second["eq_index"]
    extras = [INPUT, f"analyze/eq{i}_last.pickle", f"rg{i}.profile"]
    if profile["backend"] == "gromacs":
        extras += [f"eq{i}*.npz", f"eq{i}*.gmx/input.sha256", f"eq{i}*.gmx/stage_*/run.cpt",
                   f"eq{i}*.gmx/stage_*/final.json"]
    originals.update(signatures(db, extras))
    with tempfile.TemporaryDirectory(prefix=".stage1-", dir=destination.parent.parent) as folder:
        staging = Path(folder)/"ready"
        files = staging/db.name
        for name in originals:
            target = files/relative(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(safe_path(db, name), target)
        saved = signatures(files, originals)
        if not same_content(originals, saved):
            raise ValueError("Copied checkpoint content does not match stage 1")
        manifest = {"schema": SCHEMA, "source": source, "scripts": scripts, "profile": profile,
                    "engine_identity": record["versions"]["identity"], "dbid": db.name,
                    "uuid": second["uuid"], "eq_index": i, "completed": second["finished"],
                    "synthetic": record["synthetic"], "files": saved}
        atomic_json(staging/"snapshot.json", manifest)
        if destination.parent.exists():
            raise FileExistsError("A stage 1 snapshot already exists")
        staging.rename(destination.parent)
    signature = sha256(destination.parent/"snapshot.json")
    return {"path": checkpoint_path(profile, db.name), "manifest_sha256": signature, "eq_index": i}


def checked_process(base, step):
    stdout, stderr = (safe_path(base, step[key]) for key in ("stdout", "stderr"))
    if not stdout.is_file() or not stderr.is_file():
        raise ValueError("missing process log")
    actual = {key: file_fingerprint(path)["sha256"] for key, path in (("stdout", stdout), ("stderr", stderr))}
    if actual != step["log_sha256"]:
        raise ValueError("Process log hash mismatch")
    return {**step, "stdout_path": stdout, "stderr_path": stderr}


def install_templates(db, profile):
    for name in template_files(profile["environment"]):
        path = safe_path(db, name)
        shutil.copy2(path, db.parent/"templates"/path.name)


def resume_files(parent, profile, source, scripts, versions, *, synthetic=False):
    summary = json.loads(safe_path(parent, "release_summary.json").read_text(encoding="utf-8"))
    if summary.get("schema") != SCHEMA:
        raise ValueError("Parent has no independently saved stage-1 snapshot (schema 2 required)")
    if summary.get("source") != source or summary.get("scripts") != scripts:
        raise ValueError("Parent run source or script identity mismatch")
    records = [entry for entry in summary["profiles"] if entry.get("profile_id") == profile["profile_id"]]
    if len(records) != 1:
        raise ValueError("Parent does not contain this profile")
    record = records[0]
    if record.get("profile") != profile or record.get("synthetic") is not synthetic:
        raise ValueError("Parent profile conditions or evidence type do not match")
    if record.get("versions", {}).get("identity") != versions["identity"]:
        raise ValueError("Parent engine identity mismatch")
    first_two = record["stages"][:2]
    passed = "SYNTHETIC_PASS" if synthetic else "PASS"
    if [(s["stage"], s["status"]) for s in first_two] != [(stage, passed) for stage in STAGES[:2]]:
        raise ValueError("Parent must have verified QM and initial equilibration")
    dbid = record["dbid"]
    if not isinstance(dbid, str) or not TOKEN.fullmatch(dbid):
        raise ValueError("Invalid parent DBID")
    saved = record.get("equilibration_snapshot", {})
    if saved.get("path") != checkpoint_path(profile, dbid):
        raise ValueError("Parent has no matching independent stage-1 snapshot")
    path = safe_path(parent, saved["path"])
    manifest_path = safe_path(parent, str(relative(saved["path"]).parent/"snapshot.json"))
    if sha256(manifest_path) != saved["manifest_sha256"]:
        raise ValueError("Checkpoint manifest SHA-256 mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required = {"schema": SCHEMA, "source": source, "scripts": scripts, "profile": profile,
                "dbid": dbid, "uuid": first_two[1]["uuid"], "eq_index": first_two[1]["eq_index"],
                "completed": first_two[1]["finished"], "synthetic": synthetic,
                "engine_identity": versions["identity"]}
    if any(manifest.get(key) != value for key, value in required.items()):
        raise ValueError("Checkpoint identity mismatch")
    actual = signatures(path, list(manifest["files"]))
    if not same_content(actual, manifest["files"]):
        raise ValueError("Parent checkpoint artifact SHA-256 mismatch")
    previous = {}
    validated = []
    for step in first_two:
        process = checked_process(parent, step)
        verdict, previous = verify_stage(profile, step["stage"], path, dbid, previous, {}, process)
        if not same_content(verdict["artifacts"], step["artifacts"]):
            raise ValueError("Parent stage-1 evidence no longer matches its checkpoint")
        validated.append({**step, **verdict, "inherited": True, "parent_run": str(parent)})
    return path, actual, previous, validated


def run_process(cmd, cwd, env, timeout, stdout, stderr):
    with stdout.open("wb") as out, stderr.open("wb") as err:
        return run_tree(cmd, cwd=cwd, env=env, stdout=out, stderr=err, timeout=timeout).returncode


def execute_profile(profile, out, launch=run_process, *, synthetic=False, resume=None,
                    source=None, scripts=None, update=lambda record: None, resolve=None):
    record = plan(profile)
    record["synthetic"] = synthetic
    wrapper = out/profile["profile_id"]
    wrapper.mkdir()
    for name in ("scratch", "templates", "logs"):
        (wrapper/name).mkdir()
    env = {key: value for key, value in os.environ.items() if not key.startswith("RadonPy_") and key != "PYTHONPATH"}
    env.update(record["environment"], PYTHONPATH=str(ROOT))
    source = source if source is not None else identity()
    scripts = scripts if scripts is not None else script_hashes()
    previous = {}
    try:
        if synthetic and resolve is None:
            versions = {"identity": {"synthetic": True}, "resources": profile["resources"]}
        else:
            versions = (resolve or require_environment)(profile, env)
            verify_engine_identity(profile, versions)
        record["versions"] = versions
        if resume:
            original, files, previous, inherited = resume_files(resume, profile, source, scripts, versions, synthetic=synthetic)
            dbid = original.name
        else:
            dbid = profile["profile_id"]+"-"+uuid.uuid4().hex[:12]
        db = wrapper/dbid
        record["dbid"] = dbid
        env["RadonPy_DBID"] = dbid
        if resume:
            for name in files:
                target = db/relative(name)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(safe_path(original, name), target)
            if not same_content(signatures(db, files), files):
                raise ValueError("Restored checkpoint copy hash mismatch")
            install_templates(db, profile)
            for step, verdict in zip(record["stages"][:2], inherited):
                # Publish verified local copies of inherited stage logs for future resumes.
                for key in ("stdout", "stderr"):
                    target = wrapper/"logs"/f"{step['stage']}.{key}"
                    shutil.copy2(safe_path(resume, verdict[key]), target)
                    if sha256(target) != verdict["log_sha256"][key]:
                        raise ValueError("Restored stage log hash mismatch")
                    verdict[key] = target.relative_to(out).as_posix()
                step.update(verdict)
            record["equilibration_snapshot"] = store_checkpoint(out, profile, db, record, source, scripts)
            record["stages"][:2] = [VerifiedStage(step) for step in record["stages"][:2]]
            record["resumed_from"] = str(resume)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
        record.update(reason=str(exc), exit_code=130 if isinstance(exc, KeyboardInterrupt) else 1)
        if isinstance(exc, EnvironmentError):
            record["environment_probes"] = exc.probes
        for step in record["stages"]:
            if step["status"] != "NOT_APPLICABLE_BACKEND":
                step.update(status="BLOCKED", reason=str(exc))
        update(record)
        return record
    update(record)

    blocked = False
    for i, step in enumerate(record["stages"]):
        stage = step["stage"]
        if step.get("inherited") or step["status"] == "NOT_APPLICABLE_BACKEND":
            continue
        if blocked:
            step.update(status="BLOCKED", reason="Upstream did not complete")
            continue
        try:
            row = previous.get("row")
            if stage == "2_rst_eq" and flag(row, "check_eq") and not (resume or profile.get("always_restart", False)):
                step.update(status="NOT_REQUIRED", reason="stage 1 check_eq=true", upstream="1_eq")
                continue
            if stage == "3_tc" and not flag(row, "do_TC"):
                step.update(status="BLOCKED", reason="required TC has do_TC=false")
                blocked = True
                continue

            if stage in FRESH_PROPERTY_STAGES:
                current_row = csv_result(db / RESULTS)

                if current_row != row:
                    raise ValueError(
                        f"{stage}: upstream results were modified"
                    )

                require_fresh_property_input(
                    profile, stage, current_row,
                    previous.get("eq_index", "N")
                )

            before = stage_inputs(profile, stage, db, previous)
            step["inputs"] = before

            stdout, stderr = (wrapper/"logs"/f"{stage}.{kind}" for kind in ("stdout", "stderr"))
            step.update(started=now(), stdout=stdout.relative_to(out).as_posix(), stderr=stderr.relative_to(out).as_posix())
            update(record)
            try:
                step["exit_code"] = launch(step["command"], wrapper, env, step["timeout"], stdout, stderr)
            finally:
                step["finished"] = now()
            process = {**step, "stdout_path": stdout, "stderr_path": stderr}
            verdict, previous = verify_stage(profile, stage, db, dbid, previous, before, process)
            step.update(verdict, log_sha256={"stdout": sha256(stdout), "stderr": sha256(stderr)},
                        status="SYNTHETIC_PASS" if synthetic else "PASS", dbid=dbid)
            if stage == "0_qm":
                install_templates(db, profile)
            if stage == "1_eq":
                record["equilibration_snapshot"] = store_checkpoint(out, profile, db, record, source, scripts)
            record["stages"][i] = VerifiedStage(step)
        except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError, KeyboardInterrupt, CleanupError) as exc:
            if isinstance(exc, (KeyboardInterrupt, CleanupError, subprocess.TimeoutExpired)):
                interrupted = isinstance(exc, KeyboardInterrupt) or getattr(exc, "interrupted", False)
                record["exit_code"] = step["exit_code"] = 130 if interrupted else 124
            step.update(status="FAIL", reason=str(exc) or "interrupted")
            blocked = True
        finally:
            update(record)
    return record


def release_status(profiles, required_ids=None):
    ids = [entry["profile_id"] for entry in profiles]
    if not ids or len(set(ids)) != len(ids) or required_ids is not None and ids != required_ids:
        return PENDING
    for entry in profiles:
        if entry.get("synthetic") is not False or [step["stage"] for step in entry["stages"]] != list(STAGES):
            return PENDING
        for step in entry["stages"]:
            if entry["backend"] == "gromacs" and step["stage"] in GROMACS_EXCLUSIONS:
                if step["status"] != "NOT_APPLICABLE_BACKEND":
                    return PENDING
            elif step["stage"] == "2_rst_eq" and step["status"] == "NOT_REQUIRED":
                upstream = entry["stages"][1]
                if (step.get("upstream") != "1_eq" or not isinstance(upstream, VerifiedStage)
                        or upstream.get("check_eq") is not True or entry["profile"].get("always_restart")
                        or entry.get("resumed_from")):
                    return PENDING
            elif (not isinstance(step, VerifiedStage) or step["status"] != "PASS" or step.get("exit_code") != 0
                  or not step.get("artifacts") or step.get("dbid") != entry.get("dbid") or not step.get("log_sha256")):
                return PENDING
    return SUCCESS


def lineage_for(step):
    return {"stage": step["stage"], "log_sha256": step["log_sha256"],
            "artifact_sha256": {name: meta["sha256"] for name, meta in step["artifacts"].items()}}


def verify_manual(path, profile, source, scripts, *, synthetic=False):
    """Verify operator-provided execution records against stage snapshots."""
    evidence = json.loads(path.read_text(encoding="utf-8"))
    if evidence.get("schema") != SCHEMA:
        raise ValueError("Manual evidence requires schema 2; collect new stage records and snapshots")
    if (evidence.get("source") != source or evidence.get("scripts") != scripts or
            evidence.get("profile") != profile or evidence.get("synthetic") is not synthetic):
        raise ValueError("Manual evidence requires matching source, profiles and original scripts")
    dbid = evidence.get("dbid", "")
    if not isinstance(dbid, str) or not TOKEN.fullmatch(dbid):
        raise ValueError("Manual evidence requires the original DBID")
    versions = evidence.get("versions", {})
    engine = verify_engine_identity(profile, versions)
    steps = evidence.get("stages", [])
    if [entry.get("stage") for entry in steps] != list(STAGES):
        raise ValueError("Manual evidence needs a record for each stage in order")
    base = path.resolve().parent
    result = plan(profile)
    result.update(synthetic=synthetic, dbid=dbid, versions=versions)
    previous, previous_snapshot, previous_step = {}, None, None
    seen_snapshots, seen_logs = set(), set()
    for i, (record, step) in enumerate(zip(result["stages"], steps)):
        stage = record["stage"]
        if record["status"] == "NOT_APPLICABLE_BACKEND":
            if step.get("status") != "NOT_APPLICABLE_BACKEND":
                raise ValueError(f"{stage} is not applicable to this backend")
            continue
        if step.get("status") == "NOT_REQUIRED":
            if (stage != "2_rst_eq" or not flag(previous.get("row"), "check_eq")
                    or profile.get("always_restart") or evidence.get("resumed_from") or step.get("upstream") != "1_eq"):
                raise ValueError("Required execution cannot be marked NOT_REQUIRED")
            record.update(status="NOT_REQUIRED", reason="verified stage 1 check_eq=true", upstream="1_eq")
            continue
        if step.get("status") != ("SYNTHETIC_PASS" if synthetic else "PASS"):
            raise ValueError(f"{stage} does not claim a completed execution")
        snapshot = safe_path(base, step["snapshot"])
        if not snapshot.is_dir() or any(snapshot.is_relative_to(old) or old.is_relative_to(snapshot) for old in seen_snapshots):
            raise ValueError(f"{stage} missing or reused snapshot directory")
        seen_snapshots.add(snapshot)
        if step.get("engine_identity") != engine or step.get("resources") != profile["resources"]:
            raise ValueError(f"{stage} missing the declared engine identity or resources")
        command = step.get("command", [])
        if not isinstance(command, list) or not any(
            isinstance(arg, str) and arg.replace("\\", "/").endswith(f"AutoMD_scripts/{stage}.py") for arg in command
        ):
            raise ValueError(f"{stage} missing original script command")
        process = checked_process(base, step)
        for key in ("stdout_path", "stderr_path"):
            stat = process[key].stat()
            log_identity = stat.st_dev, stat.st_ino
            if log_identity in seen_logs:
                raise ValueError("Process log reused by another stage")
            seen_logs.add(log_identity)
        if step.get("lineage") != (lineage_for(previous_step) if previous_step else None):
            raise ValueError("Manual evidence lineage mismatch")
        if previous_step and datetime.fromisoformat(step["started"]) < datetime.fromisoformat(previous_step["finished"]):
            raise ValueError("Manual stage timestamps overlap or are out of order")
        before = stage_inputs(profile, stage, previous_snapshot, previous) if previous_snapshot else {}
        verdict, previous = verify_stage(profile, stage, snapshot, dbid, previous, before, process)
        if {key: m["sha256"] for key, m in verdict["artifacts"].items()} != step.get("artifact_sha256"):
            raise ValueError(f"{stage} missing or mismatched artifact hashes")
        record.update(verdict, **{key: step[key] for key in ("status", "started", "finished", "stdout", "stderr",
                                                             "exit_code", "log_sha256", "command")},
                      dbid=dbid, snapshot=step["snapshot"], lineage=step["lineage"])
        result["stages"][i] = previous_step = VerifiedStage(record)
        previous_snapshot = snapshot
    return result


def script_hashes():
    return {stage: sha256(ROOT/"AutoMD_scripts"/f"{stage}.py") for stage in STAGES}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--resume-from", type=Path, help="Independent, verified stage-1 checkpoint in a prior run")
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--execute", action="store_true")
    modes.add_argument("--verify-manual", type=Path, help="Validate a schema-2 scheduler evidence manifest")
    args = cli.parse_args(argv)
    try:
        profiles = load_profiles(args.config, execute=args.execute or bool(args.verify_manual))
        out = args.output_dir.resolve()
        parent = args.resume_from.resolve() if args.resume_from else None
        if parent and (not args.execute or len(profiles) != 1 or out.is_relative_to(parent)):
            raise ValueError("--resume-from requires one approved profile and output outside the parent run")
        if args.verify_manual and len(profiles) != 1:
            raise ValueError("--verify-manual requires one approved profile")
        out.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        cli.error(str(exc))
    source, scripts = identity(), script_hashes()
    summary = {"schema": SCHEMA, "source": source, "config_sha256": sha256(args.config), "started": now(),
               "scripts": scripts, "required_profile_ids": [p["profile_id"] for p in profiles],
               "profiles": [plan(profile) for profile in profiles], "release": PENDING}
    destination = out/"release_summary.json"
    code = 0
    try:
        with termination_as_interrupt():
            for i, profile in enumerate(profiles):
                if args.verify_manual:
                    try:
                        record = verify_manual(args.verify_manual, profile, source, scripts)
                    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                        record = dict(plan(profile), reason=f"manual evidence rejected: {exc}")
                elif args.execute:
                    def persist(record):
                        summary["profiles"][i] = record
                        atomic_json(destination, summary)

                    record = execute_profile(profile, out, resume=parent, source=source, scripts=scripts, update=persist)
                else:
                    continue
                summary["profiles"][i] = record
                if record.get("exit_code") in (124, 130):
                    code = record["exit_code"]
                    break
    except KeyboardInterrupt:
        code = 130
    finally:
        summary["finished"] = now()
        summary["release"] = PENDING if code else release_status(summary["profiles"], summary["required_profile_ids"])
        if code:
            summary["exit_code"] = code
        atomic_json(destination, summary)
    print(json.dumps(summary, indent=2))
    return code or int((args.execute or bool(args.verify_manual)) and summary["release"] != SUCCESS)


if __name__ == "__main__":
    raise SystemExit(main())
