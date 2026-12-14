"""Exercise release evidence with synthetic artifacts and no real engine."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from tests import run_automd_release as release
from tests.helpers import automd_contract as contract
from tests.helpers import automd_environment as engines


SOURCE = {"commit": "test-source"}
SCRIPTS = {stage: "test-script-"+stage for stage in release.STAGES}
MATERIAL_UUID = "28a4c0f1-e6b4-42fb-b532-461398bb3270"


@pytest.fixture
def profile():
    return release.load_profiles(release.ROOT/"tests/release_profiles/pe_lammps.json")[0]


def write_csv(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def completed_log(columns=("Temp", "Density"), frames=1, tag="test"):
    return "LAMMPS "+tag+"\n"+("Step "+" ".join(columns)+"\n0 "+" ".join("1" for _ in columns)
                              +"\nLoop time of 1 on 1 procs\n")*frames+"Total wall time: 0:00:01\n"


def native(path, columns=("Temp", "Density"), frames=1, tag="test"):
    if path.name.endswith(".json"):
        data = dict(engine="gromacs", schema=1, frames=[{"Step": [0], **dict.fromkeys(columns, [1.])}
                                                      for _ in range(frames)], tag=tag)
        write(path, json.dumps(data))
    else:
        write(path, completed_log(columns, frames, tag))


def molecule_file(path, bad=False):
    from radonpy.core import utils
    mol = utils.JSONToMol(str(release.ROOT/"tests/fixtures/butane_gaff2.json"))
    if bad:
        mol.GetAtomWithIdx(0).SetDoubleProp("AtomicCharge", float("nan"))
    path.parent.mkdir(parents=True, exist_ok=True)
    utils.MolToJSON(mol, str(path))


def emit_qm(db, profile, scenario):
    env = profile["environment"]
    for name in contract.template_files(env):
        path = db/name
        if name.endswith(".pickle"):
            if not (scenario == "missing_ter" and "ter_" in name):
                write(path, "synthetic pickle placeholder")
        elif name.endswith(".json"):
            if not (scenario == "missing_monomer" and "monomer_" in name):
                molecule_file(path, scenario == "qm_charge")
        else:
            params = dict(monomer_ID="PE", smiles="*CC*",
                          **dict.fromkeys(contract.effective_contract(profile, "0_qm")[1], 3.0))
            if scenario in ("qm_missing_energy", "qm_nan_energy"):
                params.pop("qm_total_energy")
                if scenario == "qm_nan_energy":
                    params["qm_total_energy"] = "nan"
            if scenario == "qm_tddft_missing":
                params.pop("qm_polarizability_sos_656")
            write_csv(path, params)
    for name in ("monomer1_psi4.log", "monomer1_psi4_polar_x1.log", "monomer1_psi4_resp.log", "ter1_psi4_resp.log",
                 "monomer1_psi4_tddft.log"):
        write(db/name, "Psi4 synthetic solver record")


def emit_eq(db, profile, row, index, mismatched=False):
    paths = contract.equilibrium_files(index, profile["backend"])
    for name in paths:
        if name.endswith("_last.json"):
            if mismatched:
                name = name.replace(f"eq{index}_", "eq1_")
            molecule_file(db/name)
        elif ".log" in name:
            native(db/name)
        else:
            write(db/name, f"synthetic native file {name}")
    write(db/"eq1.pdb", "MODEL")
    if index == 3:
        write_csv(db/contract.INPUT, {"DBID": db.name, "UUID": MATERIAL_UUID})
    write_csv(db/contract.EQ_ANALYSIS[0], {"density": row["density"]})
    write_csv(db/contract.EQ_ANALYSIS[1], {"density_sma_sd": "0.001"})


def emit_tc(db, row, scenario, tag):
    if scenario != "tc_no_log":
        native(db/"nemd_TC-MP_x.log", tag=tag)
    for name in ("nemd_TC-MP_x.in", "slabtemp_x.profile", "heatflux_left_x.profile", "heatflux_right_x.profile"):
        write(db/name, "synthetic "+name)
    keys = ["thermal_conductivity", *contract.TC_COMPONENTS]
    write_csv(db/"analyze/tc_prop_data.csv", {key: row[key] for key in keys})
    write_csv(db/"analyze/tc_conv_data.csv", {"Tgrad_check": "True", "Tgrad": 1.0})


def simulation(profile, scenario="complete", capture=None, tag="test"):
    calls = []

    def fake(command, cwd, env, timeout, stdout, stderr):
        name = Path(command[1]).stem
        calls.append(name)
        assert timeout == profile["timeout_seconds"][name]
        db = cwd/env["RadonPy_DBID"]
        db.mkdir(exist_ok=True)
        write(stdout, name+" synthetic log\nNormal termination of psi4 single point calculation\n"
              "Normal termination of psi4 polarizability\n")
        stderr.touch()
        if scenario == "timeout":
            raise subprocess.TimeoutExpired(command, timeout)
        if scenario == "interrupt":
            raise KeyboardInterrupt
        if scenario == "exit_9":
            return 9
        row = (contract.csv_result(db/contract.RESULTS) if (db/contract.RESULTS).exists() else
               {"DBID": db.name, "UUID": MATERIAL_UUID})
        index = max([3, *(int(path.stem[2:].split("_")[0]) for path in db.glob("eq*_last.data"))])
        for key in contract.effective_contract(profile, name, index)[1]:
            row[key] = "1.2"
        reanalysis = scenario in ("reanalysis", "unmet_reanalysis", "resume_reanalysis", "fake_reanalysis")
        if name == "0_qm":
            emit_qm(db, profile, scenario)
            row = None
        elif name == "1_eq":
            row.update(check_eq=str(scenario in ("already_eq", "reanalysis", "resume_parent", "fake_reanalysis",
                                                 "tc_identical", "tc_touch")), do_TC=str(scenario != "do_tc_false"))
            if scenario == "tc_identical":
                row.update(check_tc="True", **dict.fromkeys(("thermal_conductivity", *contract.TC_COMPONENTS), "1.2"))
            if scenario == "tc_touch":
                row.update(check_tc="True", **dict.fromkeys(("thermal_conductivity", *contract.TC_COMPONENTS), "1.2"))
                emit_tc(db, row, "", tag)
            if scenario == "wrong_dbid":
                row["DBID"] = "different-material"
            emit_eq(db, profile, row, 3, mismatched=scenario == "eq_index")
            if scenario == "gmx_lammps_log":
                (db/"eq3.log.gmx.json").unlink()
                native(db/"eq3.log")
        elif name == "2_rst_eq":
            row["check_eq"] = str(scenario != "eq_unmet")
            if reanalysis:
                if scenario != "fake_reanalysis":
                    shutil.copy2(db/contract.RESULTS, db/"analyze/results_new.csv")
                    for path in contract.EQ_ANALYSIS:
                        os.utime(db/path, None)
                else:
                    row = None
            else:
                emit_eq(db, profile, row, 4)
        elif name == "3_tc":
            row["check_tc"] = str(scenario != "tc_check_false")
            if scenario == "tc_touch":
                os.utime(db/"nemd_TC-MP_x.log", None)
            else:
                emit_tc(db, row, scenario, tag)
            if scenario == "tc_missing_component":
                row.pop("TC_pair")
            if scenario == "tc_no_csv":
                (db/contract.RESULTS).unlink()
                row = None
            if scenario in ("tc_old_csv", "tc_touch"):
                row = None
        elif name == "4_tg":
            if scenario == "tg_missing":
                row.pop("tg")
            if scenario != "old_results":
                suffix = ".gmx.json" if profile["backend"] == "gromacs" and scenario != "gmx_tg_lammps" else ""
                native(db/f"md_tg/tg.log{suffix}", frames=20)
                write(db/"analyze/tg.png", "synthetic cooling fit")
            else:
                row = None
        elif name == "5_sp":
            if scenario in ("sp_nan", "sp_short_nan", "sp_long_nan", "sp_short_missing", "sp_long_missing"):
                key = {"sp_nan": "sp_ele", "sp_short_nan": "sp_ele_short", "sp_long_nan": "sp_ele_long",
                       "sp_short_missing": "sp_ele_short", "sp_long_missing": "sp_ele_long"}[scenario]
                row.pop(key)
                if scenario.endswith("nan"):
                    row[key] = "nan"
            prefix = db/f"sp_calc/sp_rerun_{index}"
            columns = (*contract.SP_FRAME_COLUMNS, "v_mol0_evdw_intra", "v_mol0_ecoul_intra", "v_mol0_elong_intra")
            if profile["backend"] == "gromacs" and scenario != "gmx_sp_lammps":
                native(prefix.with_suffix(".log.gmx.json"), columns)
                for group in ("total", "mol0"):
                    base = prefix.with_name(prefix.name+"_"+group+".gmx")
                    if scenario != "sp_no_rerun" or group == "total":
                        write(base/"run.log", "Finished mdrun")
                        write(base/"run.edr", "synthetic energy record")
            else:
                native(prefix.with_suffix(".log"), columns if scenario != "sp_no_rerun" else ())
        else:
            ghz, axes = contract.field_settings(profile["environment"])
            for axis in axes:
                if scenario == "ef_axis_missing" and axis != "z":
                    continue
                if scenario != "ef_tuning_missing":
                    native(db/f"ef_{axis}_tuning.log")
                    write(db/f"ef_{axis}_tuning_last.data", "synthetic tuning checkpoint")
                file_ghz = 20.0 if scenario == "wrong_ef" else ghz
                native(db/f"ef_{file_ghz}GHz_1.2EF_{axis}.log")
                write(db/f"ef_{file_ghz}GHz_1.2EF_{axis}_last.data", "synthetic field checkpoint")
            if scenario == "ef_old_csv":
                row = None
        if row is not None:
            write_csv(db/contract.RESULTS, row)
        if capture is not None:
            shutil.copytree(db, capture/name)
        return 0

    return fake, calls


def begin(profile, path, scenario="complete", capture=None, resume=None):
    path.mkdir()
    fake, calls = simulation(profile, scenario, capture=capture)
    record = release.execute_profile(profile, path, fake, synthetic=True, source=SOURCE, scripts=SCRIPTS, resume=resume)
    release.atomic_json(path/"release_summary.json", {"schema": release.SCHEMA, "source": SOURCE,
                                                     "scripts": SCRIPTS, "profiles": [record]})
    return record, calls

@pytest.mark.parametrize("scenario,stage,wanted", [
    ("complete", "6_ef_dp", "SYNTHETIC_PASS"), ("already_eq", "2_rst_eq", "NOT_REQUIRED"),
    ("do_tc_false", "3_tc", "BLOCKED"), ("tc_check_false", "3_tc", "FAIL"),
    ("tc_no_log", "3_tc", "FAIL"), ("tc_no_csv", "3_tc", "FAIL"), ("tc_old_csv", "3_tc", "FAIL"),
    ("tc_missing_component", "3_tc", "FAIL"), ("tc_touch", "3_tc", "FAIL"),
    ("tc_identical", "3_tc", "SYNTHETIC_PASS"),
    ("qm_missing_energy", "0_qm", "FAIL"), ("qm_nan_energy", "0_qm", "FAIL"),
    ("missing_ter", "0_qm", "FAIL"), ("missing_monomer", "0_qm", "FAIL"),
    ("qm_charge", "0_qm", "FAIL"), ("qm_tddft_missing", "0_qm", "FAIL"),
    ("sp_nan", "5_sp", "FAIL"), ("sp_short_nan", "5_sp", "FAIL"), ("sp_long_missing", "5_sp", "FAIL"),
    ("sp_no_rerun", "5_sp", "FAIL"), ("tg_missing", "4_tg", "FAIL"), ("old_results", "4_tg", "FAIL"),
    ("wrong_ef", "6_ef_dp", "FAIL"), ("ef_axis_missing", "6_ef_dp", "FAIL"),
    ("ef_tuning_missing", "6_ef_dp", "FAIL"), ("ef_old_csv", "6_ef_dp", "FAIL"),
    ("eq_index", "1_eq", "FAIL"), ("eq_unmet", "2_rst_eq", "FAIL"), ("wrong_dbid", "1_eq", "FAIL"),
    ("reanalysis", "2_rst_eq", "SYNTHETIC_PASS"), ("unmet_reanalysis", "2_rst_eq", "SYNTHETIC_PASS"),
    ("fake_reanalysis", "2_rst_eq", "FAIL"),
    ("timeout", "0_qm", "FAIL"), ("exit_9", "0_qm", "FAIL"), ("interrupt", "0_qm", "FAIL"),
])
def test_stage_evidence_and_failure_propagation(tmp_path, profile, scenario, stage, wanted):
    if scenario.startswith("tc_"):
        profile["artifacts"] = {"3_tc": [contract.RESULTS]}
    if scenario == "qm_tddft_missing":
        profile["environment"]["RadonPy_Do_TDDFT"] = "True"
    if scenario == "ef_axis_missing":
        profile["environment"]["RadonPy_EFDP_EField_Axis"] = "z,x"
    if scenario in ("reanalysis", "unmet_reanalysis", "fake_reanalysis"):
        profile["always_restart"] = True
    result, called = begin(profile, tmp_path/"run", scenario)
    steps = {item["stage"]: item for item in result["stages"]}
    assert steps[stage]["status"] == wanted, result
    assert release.release_status([result]) == release.PENDING
    assert called == [name for name in release.STAGES if name in called]
    if scenario in ("reanalysis", "unmet_reanalysis"):
        assert steps[stage]["execution_kind"] == "REANALYSIS_ONLY"
    if scenario == "complete":
        assert steps["2_rst_eq"]["execution_kind"] == "ADDITIONAL_MD"
    if wanted in ("FAIL", "BLOCKED"):
        assert all(name not in called for name in release.STAGES[release.STAGES.index(stage)+1:])
    if scenario in ("timeout", "interrupt"):
        assert result["exit_code"] == (124 if scenario == "timeout" else 130)
    assert "synthetic log" in (tmp_path/"run"/steps["0_qm"]["stdout"]).read_text()


@pytest.mark.parametrize("scenario,stage,status", [
    ("complete", "5_sp", "SYNTHETIC_PASS"), ("gmx_lammps_log", "1_eq", "FAIL"),
    ("gmx_tg_lammps", "4_tg", "FAIL"), ("gmx_sp_lammps", "5_sp", "FAIL"),
    ("sp_no_rerun", "5_sp", "FAIL"), ("sp_short_missing", "5_sp", "FAIL"), ("sp_long_nan", "5_sp", "FAIL"),
])
def test_gromacs_native_contract(tmp_path, profile, scenario, stage, status):
    profile["backend"] = "gromacs"
    result, _ = begin(profile, tmp_path/"run", scenario)
    steps = {step["stage"]: step for step in result["stages"]}
    assert steps[stage]["status"] == status, result
    assert steps["3_tc"]["status"] == steps["6_ef_dp"]["status"] == "NOT_APPLICABLE_BACKEND"


def config_file(tmp_path, profile):
    path = tmp_path/"config.json"
    write(path, json.dumps(dict(profiles=[profile], required_profile_ids=[profile["profile_id"]])))
    return path


def test_plan_is_dry_and_excludes_unsupported_backend(tmp_path, profile, monkeypatch):
    profile["backend"] = "gromacs"
    config = config_file(tmp_path, profile)
    monkeypatch.setattr(release, "execute_profile", lambda *a, **k: pytest.fail("plan launched a process"))
    out = tmp_path/"plan"
    assert release.main(["--config", str(config), "--output-dir", str(out)]) == 0
    result = json.loads((out/"release_summary.json").read_text())
    planned = result["profiles"][0]["stages"]
    assert [Path(step["command"][1]).stem for step in planned] == list(release.STAGES)
    assert {step["stage"] for step in planned if step["status"] == "NOT_APPLICABLE_BACKEND"} == {"3_tc", "6_ef_dp"}
    assert "eqN.log.gmx.json" in planned[1]["contract"]["artifacts"]
    assert "sp_ele_short" in planned[5]["contract"]["quantities"]
    assert result["release"] == release.PENDING
    assert result["profiles"][0]["engine_resolution"]["GROMACS_EXEC"]["resolve_at_execution"]
    with pytest.raises(SystemExit, match="2"):
        release.main(["--config", str(config), "--output-dir", str(tmp_path/"live"), "--execute"])
    assert not (tmp_path/"live").exists()


@pytest.mark.parametrize("case,error", [
    ("repeated_axes", "axes"), ("empty_axis", "axes"),
    ("env_ter_false", "Do_Ter"), ("duplicate_ids", "identity"), ("empty_id", "identity"),
    ("restart_type", "booleans"), ("approved_type", "booleans"), ("force", "Force"),
])
def test_configuration_rejects_inconsistent_profiles(profile, tmp_path, case, error):
    env = profile["environment"]
    if case in ("repeated_axes", "empty_axis"):
        env["RadonPy_EFDP_EField_Axis"] = "z,z" if case == "repeated_axes" else "z,"
    elif case == "env_ter_false":
        env["RadonPy_Do_Ter"] = "False"
    elif case in ("duplicate_ids", "empty_id"):
        env.update(RadonPy_Monomer_ID="PE,PE" if case == "duplicate_ids" else "PE,",
                   RadonPy_SMILES="*CC*,*CO*")
    elif case == "restart_type":
        profile["always_restart"] = 1
    elif case == "approved_type":
        profile["approved"] = "true"
    else:
        env["RadonPy_TC_Force"] = "True"
    with pytest.raises(ValueError, match=error):
        release.load_profiles(config_file(tmp_path, profile))


def test_configuration_rejects_missing_resources_and_gates(profile, tmp_path):
    del profile["resources"]["RadonPy_OMP_Psi4"]
    with pytest.raises(ValueError, match="resources"):
        release.load_profiles(config_file(tmp_path, profile))


def test_resume_preserves_parent_stage_one_after_later_changes(tmp_path, profile):
    parent = tmp_path/"parent"
    record, _ = begin(profile, parent, "resume_parent")
    snapshot = parent/record["equilibration_snapshot"]["path"]
    dbid = record["dbid"]
    working = parent/profile["profile_id"]/dbid
    old = contract.signatures(snapshot, ["**/*"])
    assert "tg" not in contract.csv_result(snapshot/contract.RESULTS)
    assert "tg" in contract.csv_result(working/contract.RESULTS)
    write(working/"eq99_last.data", "later checkpoint")
    resumed, calls = begin(profile, tmp_path/"resume", "resume_reanalysis", resume=parent)
    assert calls[0] == "2_rst_eq" and resumed["dbid"] == dbid
    assert resumed["stages"][2]["execution_kind"] == "REANALYSIS_ONLY"
    assert resumed["stages"][2]["status"] == "SYNTHETIC_PASS"
    assert resumed["stages"][1]["inherited"] is True
    new_snapshot = tmp_path/"resume"/resumed["equilibration_snapshot"]["path"]
    assert contract.same_content(old, contract.signatures(new_snapshot, ["**/*"]))
    assert old == contract.signatures(snapshot, ["**/*"])
    assert (working/"eq99_last.data").exists()


@pytest.mark.parametrize("case,error", [
    ("profile", "profile"),
    ("engine", "engine"), ("synthetic", "evidence type"), ("missing", "SHA-256"),
    ("symlink", "symlink"), ("path", "independent"),
    ("old_schema", "independently"), ("upstream", "verified QM"),
])
def test_resume_rejects_bad_parent(tmp_path, profile, case, error):
    assert_resume_rejected(tmp_path, profile, case, error)


def test_resume_checks_parent_hashes_and_original_scripts(tmp_path, profile):
    for case, error in (("source", "source"), ("scripts", "source"), ("tampered", "SHA-256")):
        folder = tmp_path/case
        folder.mkdir()
        assert_resume_rejected(folder, profile, case, error)


def assert_resume_rejected(tmp_path, profile, case, error):
    parent = tmp_path/"parent"
    record, _ = begin(profile, parent, "resume_parent")
    manifest = parent/"release_summary.json"
    source, scripts, versions = SOURCE, SCRIPTS, record["versions"]
    payload = json.loads(manifest.read_text())
    if case == "source":
        source = {"commit": "other"}
    elif case == "scripts":
        scripts = {}
    elif case == "profile":
        profile = dict(profile, always_restart=True)
    elif case == "engine":
        versions = {"identity": {"lammps": "different"}}
    elif case in ("missing", "tampered", "symlink"):
        item = parent/record["equilibration_snapshot"]["path"]/"eq3.dump"
        if case == "tampered":
            item.write_text("tampered")
        else:
            item.unlink()
            if case == "symlink":
                item.symlink_to(manifest)
    elif case == "path":
        payload["profiles"][0]["equilibration_snapshot"]["path"] = "../outside"
    elif case == "old_schema":
        payload.pop("schema")
    elif case == "upstream":
        payload["profiles"][0]["stages"][0]["status"] = "FAIL"
    release.atomic_json(manifest, payload)
    with pytest.raises(ValueError, match=error):
        release.resume_files(parent, profile, source, scripts, versions, synthetic=case != "synthetic")


def test_copy_failure_does_not_publish_checkpoint(tmp_path, profile, monkeypatch):
    copy = shutil.copy2

    def fail_snapshot(src, dst):
        if ".stage1-" in str(dst):
            raise OSError("synthetic disk-full")
        return copy(src, dst)

    monkeypatch.setattr(shutil, "copy2", fail_snapshot)
    result, called = begin(profile, tmp_path/"run")
    assert called == ["0_qm", "1_eq"]
    assert result["stages"][1]["status"] == "FAIL"
    assert not list((tmp_path/"run").rglob("snapshot.json"))


def test_aggregate_cannot_skip_a_required_stage(tmp_path, profile):
    result, _ = begin(profile, tmp_path/"run")
    result = json.loads(json.dumps(result))
    result["synthetic"] = False
    for step in result["stages"]:
        step["status"] = "PASS"
    assert release.release_status([result]) == release.PENDING
    result["stages"][0].update(status="NOT_REQUIRED", reason="fixture attempted to skip QM")
    assert release.release_status([result]) == release.PENDING


@pytest.fixture
def scheduler_evidence(tmp_path, profile):
    base = tmp_path/"manual"
    base.mkdir()
    capture = base/"snapshots"
    capture.mkdir()
    result, _ = begin(profile, base/"launches", capture=capture)
    assert all(step["status"] == "SYNTHETIC_PASS" for step in result["stages"]), result
    versions = {"resources": profile["resources"], "identity": {name: {
        "path": str(base/name), "banner": "synthetic "+name, "sha256": "0"*64}
        for name in ("python", "lammps", "mpi")}}
    versions["identity"].update(rdkit="fixture RDKit", psi4="fixture Psi4")
    steps = []
    previous = None
    for step in result["stages"]:
        item = dict(step, snapshot=f"snapshots/{step['stage']}", stdout="launches/"+step["stdout"],
                    stderr="launches/"+step["stderr"], lineage=release.lineage_for(previous) if previous else None,
                    artifact_sha256={path: info["sha256"] for path, info in step["artifacts"].items()},
                    resources=profile["resources"], engine_identity=versions["identity"])
        steps.append(item)
        previous = step
    path = base/"evidence.json"
    metadata = {"schema": release.SCHEMA, "versions": versions, "source": SOURCE, "scripts": SCRIPTS,
                "profile": profile, "dbid": result["dbid"], "synthetic": True, "stages": steps}
    return path, metadata


@pytest.mark.parametrize("case,error", [
    ("complete", ""), ("old_schema", "schema 2"), ("synthetic", "matching source"),
    ("wrong_source", "matching source"), ("wrong_scripts", "matching source"), ("wrong_profile", "matching source"),
    ("missing-stage", "each stage in order"), ("order", "each stage in order"), ("exit", "successful process exit"),
    ("missing-log", "missing process log"), ("log_hash", "log hash mismatch"),
    ("missing_engine", "Missing engine identity"), ("bad_resources", "engine identity or resources"),
    ("snapshot", "reused snapshot"), ("same_log", "log reused"),
    ("lineage", "lineage mismatch"), ("invalid-hash", "mismatched artifact hashes"),
    ("not_required", "cannot be marked NOT_REQUIRED"),
])
def test_manual_evidence_rejected_when_incomplete(profile, scheduler_evidence, case, error):
    case = case.replace("-", "_")
    path, data = scheduler_evidence
    first, second, third = data["stages"][:3]
    if case == "old_schema":
        data.pop("schema")
    if case == "wrong_source":
        data["source"] = {}
    if case == "wrong_scripts":
        data["scripts"] = {}
    if case == "wrong_profile":
        data["profile"] = {}
    if case == "missing_stage":
        data["stages"].pop()
    if case == "order":
        data["stages"][:2] = [second, first]
    if case == "exit":
        first["exit_code"] = 5
    if case == "missing_log":
        (path.parent/first["stdout"]).unlink()
    if case == "log_hash":
        write(path.parent/first["stdout"], "different stdout")
    if case == "missing_engine":
        data["versions"]["identity"].pop("mpi")
    if case == "bad_resources":
        first["resources"] = {}
    if case == "snapshot":
        second["snapshot"] = first["snapshot"]
    if case == "same_log":
        second["stdout"] = first["stdout"]
        second["log_sha256"] = dict(second["log_sha256"], stdout=first["log_sha256"]["stdout"])
    if case == "lineage":
        second["lineage"] = None
    if case == "invalid_hash":
        first["artifact_sha256"] = {}
    if case == "not_required":
        third.update(status="NOT_REQUIRED", upstream="1_eq")
    release.atomic_json(path, data)
    if error:
        with pytest.raises((ValueError, FileNotFoundError), match=error):
            release.verify_manual(path, profile, SOURCE, SCRIPTS, synthetic=case != "synthetic")
    else:
        result = release.verify_manual(path, profile, SOURCE, SCRIPTS, synthetic=True)
        assert all(step["status"] == "SYNTHETIC_PASS" for step in result["stages"])
        assert release.release_status([result]) == release.PENDING


def mock_engines(tmp_path, include_default=True):
    directory = tmp_path/"engines"
    directory.mkdir()
    names = ["lmp", "mpirun", "mpi_other", "gmx", "gmx_override", "nvidia-smi"]
    if include_default:
        names.append("lmp_mpi")
    for name in names:
        path = directory/name
        write(path, "#!/bin/sh\n")
        path.chmod(0o700)
    return directory


def fake_probe(argv, **kwargs):
    marker = argv[-1]
    banner = ("LAMMPS CUDA build" if marker == "-h" else "1.11" if "import psi4" in marker else
              "GROMACS CUDA thread_mpi" if Path(argv[0]).name.startswith("gmx") else
              "GPU 0: test adapter" if marker == "-L" else "version fixture")
    return subprocess.CompletedProcess(argv, 0, banner, "")


@pytest.mark.parametrize("case", ["default", "override", "gromacs_default", "gromacs_override"])
def test_environment_probe_and_launch_share_resolved_engines(tmp_path, profile, monkeypatch, case):
    folder = mock_engines(tmp_path, include_default=case != "override")
    for key in ("LAMMPS_EXEC", "GROMACS_EXEC", "MPI_EXEC"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PATH", str(folder))
    chosen_lmp = "lmp" if case == "override" else "lmp_mpi"
    if case == "override":
        monkeypatch.setenv("LAMMPS_EXEC", chosen_lmp)
    if case.startswith("gromacs"):
        profile["backend"] = "gromacs"
        profile["resources"]["RadonPy_MPI"] = 1
    if case == "gromacs_override":
        monkeypatch.setenv("GROMACS_EXEC", "gmx_override")
    seen = []

    def resolve(profile, env):
        def probe(argv, **kwargs):
            seen.append((argv, kwargs["env"]))
            return fake_probe(argv, **kwargs)
        return engines.require_environment(profile, env, probe=probe)

    def stop_at_launch(cmd, cwd, env, timeout, stdout, stderr):
        assert all(probe_env is env for _, probe_env in seen)
        assert env["LAMMPS_EXEC"] == str(folder/chosen_lmp)
        assert any(argv == [str(folder/"mpirun"), "-n", "1", env["LAMMPS_EXEC"], "-h"] for argv, _ in seen)
        if profile["backend"] == "gromacs":
            assert env["GROMACS_EXEC"] == str(folder/("gmx_override" if case.endswith("override") else "gmx"))
            assert any(argv == [env["GROMACS_EXEC"], "--version"] for argv, _ in seen)
        stdout.touch()
        stderr.touch()
        return 9  # Stop before accepting any synthetic engine output.

    result = release.execute_profile(profile, tmp_path, stop_at_launch, synthetic=True, resolve=resolve,
                                     source=SOURCE, scripts=SCRIPTS)
    assert result["stages"][0]["exit_code"] == 9
    assert result["versions"]["identity"]["lammps"]["wrapper"] is True
    assert release.release_status([result]) == release.PENDING


@pytest.mark.parametrize("case,message", [
    ("mpi_override", "differs"), ("path", "PATH"),
    ("psi4_missing", "psi4 probe"), ("probe_timeout", "lammps probe"),
    ("gpu_missing", "CUDA devices"), ("gmx_wrong_mpi", "external MPI"),
])
def test_environment_blocks_unusable_identity(tmp_path, profile, monkeypatch, case, message):
    assert_environment_blocked(tmp_path, profile, monkeypatch, case, message)


def test_environment_missing_executable_is_blocked(profile, tmp_path, monkeypatch):
    assert_environment_blocked(tmp_path, profile, monkeypatch, "lmp_only", "lmp_mpi")


def assert_environment_blocked(tmp_path, profile, monkeypatch, case, message):
    folder = mock_engines(tmp_path, include_default=case != "lmp_only")
    for name in ("LAMMPS_EXEC", "GROMACS_EXEC", "MPI_EXEC"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PATH", "." if case == "path" else str(folder))
    if case == "mpi_override":
        monkeypatch.setenv("MPI_EXEC", str(folder/"mpi_other"))
    if case == "gpu_missing":
        profile["resources"]["RadonPy_GPU"] = 2
    if case == "gmx_wrong_mpi":
        profile["backend"] = "gromacs"

    def probe(argv, **kwargs):
        if case == "psi4_missing" and "import psi4" in argv[-1]:
            return subprocess.CompletedProcess(argv, 1, "", "No module named psi4")
        if case == "probe_timeout" and argv[-1] == "-h":
            raise subprocess.TimeoutExpired(argv, 20)
        return fake_probe(argv, **kwargs)

    def resolve(profile, env):
        return engines.require_environment(profile, env, probe=probe)

    record = release.execute_profile(profile, tmp_path, lambda *args: pytest.fail("compute launched"), resolve=resolve,
                                     synthetic=True, source=SOURCE, scripts=SCRIPTS)
    assert all(step["status"] in ("BLOCKED", "NOT_APPLICABLE_BACKEND") for step in record["stages"])
    assert message in record["reason"]
    assert release.release_status([record]) == release.PENDING


@pytest.mark.parametrize("body", [
    # No numeric rows
    "Step Temp Density\n"
    "Loop time of 1\n",

    # Non-finite value
    "Step Temp Density\n"
    "0 300 NaN\n"
    "Loop time of 1\n",

    # Missing column
    "Step Temp Density\n"
    "0 300\n"
    "Loop time of 1\n",

    # Unfinished thermo block
    "Step Temp Density\n"
    "0 300 0.95\n",

    # Explicit engine error
    "Step Temp Density\n"
    "0 300 0.95\n"
    "ERROR: calculation failed\n"
    "Loop time of 1\n",
])
def test_invalid_lammps_native_log(tmp_path, body):
    path = tmp_path / "test.log"
    path.write_text(
        body + "Total wall time: 0:00:01\n",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):
        contract.native_log(
            path,
            required_columns=("Temp", "Density")
        )


@pytest.mark.parametrize("frame", [
    {"Step": [0], "Temp": [], "Density": [1.0]},
    {"Step": [0], "Temp": [300.0], "Density": ["NaN"]},
    {"Step": [0], "Temp": [300.0], "Density": [float("nan")]},
    {"Step": [0], "Temp": [300.0], "Density": [float("inf")]},
    {"Step": [0], "Temp": [300.0, 301.0], "Density": [1.0]},
])
def test_invalid_gromacs_native_log(tmp_path, frame):
    path = tmp_path / "tg.log.gmx.json"

    path.write_text(
        json.dumps({
            "schema": 1,
            "engine": "gromacs",
            "frames": [frame] * 20
        }),
        encoding="utf-8"
    )

    with pytest.raises(ValueError):
        contract.native_log(
            path,
            required_columns=("Temp", "Density"),
            minimum_frames=20
        )


@pytest.mark.parametrize("target,key", [
    ("4_tg", "tg"),
    ("5_sp", "sp_ele_short"),
    ("6_ef_dp", None),
])
def test_stale_property_rejected_before_launch(
    tmp_path, profile, target, key
):
    if key is None:
        key = contract.ef_quantities(
            profile["environment"]
        )[1]

    fake, calls = simulation(profile)

    def launch(command, cwd, env, timeout, stdout, stderr):
        code = fake(
            command, cwd, env, timeout, stdout, stderr
        )

        if Path(command[1]).stem == "1_eq":
            path = (
                cwd / env["RadonPy_DBID"]
                / contract.RESULTS
            )
            row = contract.csv_result(path)
            row[key] = "123.456"
            write_csv(path, row)

        return code

    result = release.execute_profile(
        profile, tmp_path, launch,
        synthetic=True,
        source=SOURCE,
        scripts=SCRIPTS
    )

    step = next(
        s for s in result["stages"]
        if s["stage"] == target
    )

    assert step["status"] == "FAIL"
    assert "pre-existing property results" in step["reason"]
    assert key in step["reason"]
    assert target not in calls
    assert release.release_status([result]) == release.PENDING

    