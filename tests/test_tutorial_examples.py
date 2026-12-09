"""Revision regression tests for the runnable tutorial contracts."""
import csv
import hashlib
import importlib
import json
import subprocess
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "docs/examples/tutorials"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    return SimpleNamespace(**{name: importlib.import_module(script) for name, script in {
        "common": "tutorial_common", "transport": "thermal_conductivity",
        "optical": "optical_properties", "field": "dielectric_response", "automd": "automated_workflows",
    }.items()})


def thermo(steps):
    steps = np.asarray(steps)
    return pd.DataFrame(dict(Time=steps * 0.2, Temp=300., Lx=45., Volume=125000.,
                             v_heatflux=steps / 1e5), index=pd.Index(steps, name="Step"))


def test_combined_thermo_and_analysis_window(modules, tmp_path):
    production, decomposition = thermo(range(5001)), thermo(range(5000, 5501))
    frame, _ = modules.transport.transport_thermo([thermo(range(4)), production, decomposition],
                                                  "decomposition", "x")
    assert len(frame) == 5502 and list(frame.index[5000:5002]) == [5000, 5000]
    spy = Mock(prop_df=pd.DataFrame([{"thermal_conductivity": 0.1}]),
               conv_df=pd.DataFrame([{"Qgrad": 7.}]), Tgrad_data={"Tgrad_check": False})
    opts = dict(analysis_init=4000, analysis_last=None, stage="decomposition")
    props = modules.transport.fit_transport(spy, frame, list(range(1, 5501)), opts, tmp_path)
    spy.calc_tc.assert_called_once_with(init=4000, last=None, decomp=True, save=True, save_name=str(tmp_path))
    assert props["analysis_window"]["thermo_records"] == 1502
    assert not props["Tgrad_check"]
    with pytest.raises(ValueError, match="windows"):
        modules.transport.fit_transport(spy, frame, list(range(20)), opts, tmp_path)
    with pytest.raises(ValueError, match="windows"):
        modules.transport.fit_transport(spy, frame, list(range(5500)),
                                        dict(opts, analysis_init=5496), tmp_path)


@pytest.mark.parametrize("case", ["missing", "warmup", "nan", "reversed", "overlap", "repeat"])
def test_invalid_transport_blocks(modules, case):
    left, right = thermo(range(10)), thermo(range(9, 20))
    if case == "missing":
        blocks = [right]
    else:
        if case == "warmup":
            left = left.drop(columns="v_heatflux")
        if case == "nan":
            right.iloc[0, 0] = np.nan
        if case == "reversed":
            right = right.iloc[::-1]
        if case == "overlap":
            right = thermo(range(8, 20))
        if case == "repeat":
            right = thermo([9, 10, 10, 11])
        blocks = [left, right]
    with pytest.raises((ValueError, KeyError)):
        modules.transport.transport_thermo(blocks, "decomposition", "x")


@pytest.mark.parametrize("stage", ["mp", "langevin"])
def test_single_block_matches_native_selection(modules, stage):
    good = thermo(range(10)).assign(v_heatfin=1., v_heatfout=-1.)
    frame, _ = modules.transport.transport_thermo([pd.DataFrame(), good], stage, "x")
    assert list(frame.index) == list(good.index)
    with pytest.raises((ValueError, KeyError)):
        modules.transport.transport_thermo([good, pd.DataFrame()], stage, "x")


def output(root, role, content):
    path = root / f"{role}.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    return dict(path=path.name, role=role, size=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def upstream(tmp_path, common, tutorial, stage, backend, artifacts=(), **kwargs):
    root = tmp_path / (tutorial + "-" + stage)
    root.mkdir()
    manifest = dict(schema_version=1, status="complete", material="PE", mode="scientific",
                    tutorial_id=tutorial, stage=stage, run_id=root.name,
                    settings={"backend": backend}, radonpy=common.radonpy_source_identity(),
                    model={"charge_method": "RESP"}, artifacts=list(artifacts), diagnostics={})
    manifest.update(kwargs)
    common.record_json(root / "run_manifest.json", manifest)
    return root, manifest


@pytest.mark.parametrize("material,mass", [("PE", 28.054), ("PS", 104.152), ("PMMA", 100.117)])
def test_static_repeat_mass(modules, tmp_path, monkeypatch, material, mass):
    from radonpy.core import calc
    import radonpy.sim as sim

    qm = SimpleNamespace(
        polarizability=lambda *args, **kwargs: {
            "qm_polarizability": 5.0
        }
    )
    monkeypatch.setattr(sim, "qm", qm, raising=False)

    from rdkit.Chem import Descriptors
    from rdkit.Chem import rdMolInterchange
    from rdkit import Chem

    Chem.rdMolInterchange = rdMolInterchange
    cm = modules.common
    mol = cm.molecule(cm.MATERIALS[material]["repeat"])
    assert calc.molecular_weight(mol) == pytest.approx(mass, abs=0.005)
    assert Descriptors.MolWt(mol) - mass == pytest.approx(6.032, abs=0.005)
    path = cm.write_molecule(mol, tmp_path / "repeat.json")
    parent = tmp_path, {"artifacts": [dict(path=path.name, role="repeat", size=path.stat().st_size,
                                           sha256=cm.checksum(path))]}
    (tmp_path / "analyze").mkdir()
    monkeypatch.setattr(qm, "polarizability", lambda *args, **kwargs: {"qm_polarizability": 5.})
    opts = dict(cm.defaults(modules.optical.SPEC), stage="static", density=1.0, material=material)
    _, files = modules.optical.execute(opts, tmp_path, parent)
    values = json.loads(files["optical"].read_text(encoding="utf-8"))
    assert values["molar_mass_g_mol"] == pytest.approx(mass, abs=0.005)
    assert values["refractive_index"] == pytest.approx(calc.refractive_index(5., 1., mass), abs=1e-5)


@pytest.mark.parametrize("case", ["valid", "source", "version", "stage", "material", "mode", "status", "role",
                                 "duplicate", "hash", "path", "bool", "nan", "no_density", "false", "string"])
def test_index_primary_and_secondary_regression(modules, tmp_path, case):
    cm = modules.common
    optical = modules.optical
    stage = "sos" if case == "stage" else "static"
    static_root, static = upstream(tmp_path, cm, "S06", stage, "psi4")
    static["artifacts"] = [output(static_root, "optical", {
        "qm_polarizability": True if case == "bool" else 5.,
        "molar_mass_g_mol": 28.054, "mass_definition": "repeat_excluding_linkers"})]
    cm.record_json(static_root / "run_manifest.json", static)
    eq_root, eq = upstream(tmp_path, cm, "S02", "properties", "lammps")
    value = float("nan") if case == "nan" else 0.9
    eq["diagnostics"] = {"check_eq": {"false": False, "string": "True"}.get(case, True),
                         "density_g_cm3": value}
    eq["artifacts"] = [output(eq_root, "properties", {
        "properties": {} if case == "no_density" else {"density": 0.9}, "check_eq": True})]
    if case == "duplicate":
        eq["artifacts"] *= 2
    if case == "role":
        eq["artifacts"].clear()
    if case == "hash":
        eq["artifacts"][0]["sha256"] = "0" * 64
    if case == "path":
        eq["artifacts"][0]["path"] = "../properties.json"
    if case in ("source", "version"):
        key = "source_sha256" if case == "source" else "version"
        eq["radonpy"][key] = "old"
    if case in ("material", "mode", "status"):
        eq[case] = {"material": "PS", "mode": "smoke", "status": "running"}[case]
    (eq_root / "run_manifest.json").write_text(json.dumps(eq), encoding="utf-8")
    opts = dict(cm.defaults(optical.SPEC), mode="scientific", material="PE",
                input_run=str(static_root), density_run=str(eq_root), output_dir=str(tmp_path / "runs"))
    if case != "valid":
        with pytest.raises((KeyError, ValueError)):
            cm.run_lesson(optical.SPEC, opts, optical.execute)
        return
    result = cm.run_lesson(optical.SPEC, opts, optical.execute)
    m = json.loads(result.read_text())
    assert m["settings"]["backend"] == "none"
    assert {entry["artifact_role"] for entry in m["lineage"]} == {"optical", "properties"}
    optical_values = json.loads(cm.artifact((result.parent, m), "optical").read_text())
    assert optical_values["refractive_index"] > 1
    # The real S07 path validates the optical input before starting a field run.
    options = dict(cm.defaults(modules.field.SPEC), mode="scientific", material="PE", stage="field",
                   optical_run=str(result.parent))
    from unittest.mock import patch
    with patch.object(modules.field, "state_from", side_effect=RuntimeError("qualified optical reached field")):
        with pytest.raises(RuntimeError, match="reached field"):
            modules.field.execute(options, tmp_path, None)
    with pytest.raises(ValueError, match="scientific field"):
        modules.field.execute(dict(options, mode="smoke"), tmp_path, None)


def test_index_in_fresh_process_without_psi4(tmp_path):
    program = """
import importlib.abc
import json
from pathlib import Path
import sys


class UnavailableQM(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'psi4':
            raise ModuleNotFoundError('Psi4 unavailable in this regression', name=fullname)
        if fullname == 'radonpy.sim.qm':
            raise AssertionError('The index stage attempted to import the QM module')


sys.meta_path.insert(0, UnavailableQM())
sys.path.insert(0, sys.argv[2])
sys.path.insert(0, sys.argv[1])
import radonpy
assert Path(radonpy.__file__).resolve() == (
    Path(sys.argv[2]) / "radonpy/__init__.py"
).resolve()
import optical_properties
from tutorial_common import artifact, defaults, plan, run_lesson
from radonpy.core import calc

options = dict(defaults(optical_properties.SPEC), density=1., polarizability=5., molar_mass=100.)
assert plan(optical_properties.SPEC, options)['backend'] == 'none'
result = run_lesson(optical_properties.SPEC, options, optical_properties.execute)
data = json.loads(result.read_text(encoding='utf-8'))
assert data['settings']['backend'] == 'none'
values = json.loads(artifact((result.parent, data), 'optical').read_text(encoding='utf-8'))
assert values['refractive_index'] == calc.refractive_index(5., 1., 100.)
assert 'psi4' not in sys.modules and 'radonpy.sim.qm' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", program, str(EXAMPLES), str(ROOT)],
        cwd=tmp_path,
        check=True,
    )

def test_viewer_is_optional_and_checks_artifact(modules, tmp_path, monkeypatch, capsys):
    from rdkit import Chem
    from rdkit.Chem import rdMolInterchange

    Chem.rdMolInterchange = rdMolInterchange
    cm = modules.common
    path = cm.write_molecule(cm.molecule("*CC*"), tmp_path / "chain.json")
    item = dict(role="PE_chain", path=path.name, size=path.stat().st_size, sha256=cm.checksum(path))
    manifest = tmp_path / "run_manifest.json"
    cm.record_json(manifest, dict(status="complete", artifacts=[item]))
    cm.show_molecule_3d(None, "PE_chain")
    cm.show_molecule_3d(manifest, "wrong-role")
    cm.show_molecule_3d(manifest, "PE_chain", max_atoms=1)
    assert "Viewer atom limit" in capsys.readouterr().out
    monkeypatch.setitem(sys.modules, "py3Dmol", None)
    cm.show_molecule_3d(manifest, "PE_chain")
    assert "Optional viewer" in capsys.readouterr().out
    mock = Mock()
    monkeypatch.setitem(sys.modules, "py3Dmol", mock)
    cm.show_molecule_3d(manifest, "PE_chain")
    view = mock.view.return_value
    assert "M  END" in view.addModel.call_args.args[0]
    view.show.assert_called_once()
    cm.record_json(manifest, dict(status="complete", artifacts=[dict(item, sha256="bad")]))
    with pytest.raises(ValueError, match="checksum"):
        cm.show_molecule_3d(manifest, "PE_chain")


def csv_write(path, **values):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values))
        writer.writeheader()
        writer.writerow(values)


@pytest.mark.parametrize("case", ["valid", "gromacs", "root", "work", "name", "material", "backend",
                                 "source", "running", "missing", "damaged", "symlink", "composition",
                                 "all", "unapproved", "bad_gate", "child_failure"])
def test_automd_resume_fixture(modules, tmp_path, monkeypatch, case):
    cm, automd = modules.common, modules.automd
    old, manifest = upstream(tmp_path, cm, "A01", "batch", "automd")
    old.replace(tmp_path / "A01-batch-old")
    old = tmp_path / "A01-batch-old"
    work = old / "work"
    db = work / ("PE-" + old.name)
    (db / "analyze").mkdir(parents=True)
    (old / "analyze").mkdir()
    backend = "gromacs" if case == "gromacs" else "lammps"
    save = db / "analyze" / "results.csv"
    recipe = cm.MATERIALS["PE"]
    context = dict(DBID=db.name, monomer_ID="PE", smiles_list=recipe["repeat"], ter_ID_1="CH3",
                   temp=300., press=1., check_eq=case not in ("bad_gate", "gromacs"), do_TC=True,
                   check_tc=False, density=0.9, copoly_ratio_list=0.5 if case == "composition" else 1)
    csv_write(save, **context)
    checkpoint = ["analyze/eq3_last.json", "eq3.xtc", "eq1.pdb", "eq3_last.data",
                  "eq3.log.gmx.json" if backend == "gromacs" else "eq3.log",
                  "eq3.data.json" if backend == "gromacs" else "eq3.data"]
    for filename in checkpoint:
        (db / filename).write_text("synthetic fixture", encoding="utf-8")
    # Native parsing is isolated in this test; file identities and copy are real.
    monkeypatch.setattr(automd, "validate_checkpoint_files", Mock())
    signatures = automd.file_signatures(db, ["analyze/results.csv", *checkpoint])
    plan = old / "analyze" / "PE_plan.json"
    cm.record_json(plan, {"environment": {
        "RadonPy_DBID": db.name, "RadonPy_Monomer_ID": "PE", "RadonPy_TER_ID": "CH3",
        "RadonPy_SMILES": recipe["repeat"], "RadonPy_SMILES_TER": recipe["terminus"], "RadonPy_MD_Solver": backend}})
    batch = old / "analyze" / "batch.json"
    cm.record_json(batch, dict(launched=True, materials=[dict(
        material="PE", plan=plan.name, plan_sha256=cm.checksum(plan), checkpoint=signatures,
        stages=[dict(stage="1_eq", exit=0, valid=True)])]))
    artifact = dict(path="analyze/batch.json", role="batch", size=batch.stat().st_size, sha256=cm.checksum(batch))
    manifest.update(run_id=old.name, model=recipe, artifacts=[artifact], settings={"selected":{"backend":backend}})
    if case == "running":
        manifest["status"] = "running"
    if case == "source":
        manifest["radonpy"]["source_sha256"] = "bad"
    cm.record_json(old / "run_manifest.json", manifest)
    supplied = {"root": old, "work": work}.get(case, db)
    if case == "name":
        supplied = db.rename(work / f"{db.name}-other")
    if case == "missing":
        (db / "eq3.xtc").unlink()
    if case == "damaged":
        (db / "eq3.xtc").write_text("modified", encoding="utf-8")
    if case == "symlink":
        (db / "escape").symlink_to(tmp_path, target_is_directory=True)
    options = dict(cm.defaults(automd.SPEC), mode="scientific", material="PS" if case=="material" else "PE",
                   backend="gromacs" if case == "backend" else backend,
                   launch=case!="unapproved", all_materials=case=="all",
                   output_dir=str(tmp_path/"runs"), resume_from=str(supplied),
                   automd_dir=str(EXAMPLES.parents[2] / "AutoMD_scripts"))
    executed = []
    def stage(command, *, env, cwd, shell, **kwargs):
        assert not shell and Path(command[1]).is_absolute()
        name = Path(command[1]).stem
        executed.append(name)
        target = cwd / env["RadonPy_DBID"] / "analyze" / "results.csv"
        row = automd.csv_record(target)
        assert row["DBID"] == env["RadonPy_DBID"]
        if case == "child_failure":
            return SimpleNamespace(returncode=5)
        row.update(last_stage=name, check_tc=name == "3_tc", check_eq=case != "bad_gate")
        csv_write(target, **row)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(automd.subprocess, "run", stage)
    if case in ("valid", "gromacs"):
        result = cm.run_lesson(automd.SPEC, options, automd.execute)
        data = json.loads(result.read_text())
        resumed = data["diagnostics"]["resume"]
        assert resumed["old_dbid"] == db.name and resumed["run_id"] == old.name
        assert resumed["manifest_sha256"] == cm.checksum(old / "run_manifest.json")
        assert resumed["files"] == signatures
        assert resumed["new_dbid"] == "PE-" + result.parent.name
        assert executed == (["2_rst_eq", "4_tg", "5_sp"] if case == "gromacs"
                            else ["3_tc", "4_tg", "5_sp", "6_ef_dp"])
        assert automd.file_signatures(db, signatures) == signatures
    else:
        with pytest.raises((ValueError, FileNotFoundError)):
            cm.run_lesson(automd.SPEC, options, automd.execute)
        assert executed == {"bad_gate": ["2_rst_eq"], "child_failure": ["3_tc"]}.get(case, [])
        if case in ("bad_gate", "child_failure"):
            result, = (tmp_path/"runs").rglob("run_manifest.json")
            data = json.loads(result.read_text())
            assert data["status"] == "failed" and any(item["role"] == "batch" for item in data["artifacts"])
