"""Exercise the published tutorials and independently inspect their artifacts."""
import csv
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT/"docs/examples/tutorials"


def catalog():
    with (ROOT/"docs/qa/tutorial_matrix.csv").open(encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["mode"] == "smoke"]


@pytest.fixture(scope="module")
def tutorial():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(str(EXAMPLES))
        from tutorial_common import defaults, run_lesson

        def execute(name, root, **changes):
            module = importlib.import_module(name)
            options = {**defaults(module.SPEC), "output_dir": str(root), **changes}
            return run_lesson(module.SPEC, options, module.execute)
        yield execute


def artifacts(manifest):
    from tutorial_common import artifact
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["status"] == "complete"
    return data, {entry["role"]: artifact((manifest.parent, data), entry["role"]) for entry in data["artifacts"]}


@pytest.mark.parametrize("row", catalog(), ids=lambda row: row["tutorial_id"]+"-"+row["substage"])
def test_published_stage_plan(row, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    from tutorial_common import defaults, plan
    path = ROOT/row["script"]
    lesson = importlib.import_module(path.stem)
    assert Path(lesson.__file__).resolve() == path.resolve()
    options = defaults(lesson.SPEC)
    options.update(stage=row["substage"], material=row["material"], output_dir=str(tmp_path/"never-written"))
    preview = plan(lesson.SPEC, options)
    assert preview["tutorial"] == row["tutorial_id"] and preview["stage"] == row["substage"]
    assert preview["mode"] == "smoke" and preview["settings"] == lesson.SPEC["stages"][row["substage"]]["smoke"]
    assert "run_manifest.json" in preview["outputs"]
    assert not (tmp_path/"never-written").exists()
    with pytest.raises(ValueError, match="Unknown stage"):
        plan(lesson.SPEC, dict(options, stage="missing"))


@pytest.fixture
def seeded_embedding(monkeypatch):
    make_parameters = AllChem.ETKDGv3

    def parameters():
        options = make_parameters()
        options.randomSeed = 2026
        return options

    monkeypatch.setattr(AllChem, "ETKDGv3", parameters)


def test_architectures_smoke(tmp_path, tutorial, seeded_embedding):
    from tutorial_common import read_molecule
    _, outputs = artifacts(tutorial("polymer_architectures", tmp_path))
    composition = json.loads(outputs["composition"].read_text())
    counts = composition["copolymer_realized_residues"]
    assert counts["alternating"] == counts["block"]
    assert counts["alternating"]["PE"] == counts["alternating"]["PS"] > 0
    assert sum(counts["random"].values()) == sum(counts["block"].values())
    for name in ("alternating", "random", "block"):
        model = read_molecule(outputs[name])
        assert len(Chem.GetMolFrags(model)) == 1
        assert all(atom.GetAtomicNum() > 0 and atom.GetIsotope() < 3 for atom in model.GetAtoms())
        assert np.isfinite(model.GetConformer().GetPositions()).all()
        bonds = [tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))) for bond in model.GetBonds()]
        assert len(bonds) == len(set(bonds))


def test_mixture_smoke(tmp_path, tutorial, seeded_embedding):
    from tutorial_common import read_molecule
    data, outputs = artifacts(tutorial("mixtures_and_solutions", tmp_path))
    model = read_molecule(outputs["cell"])
    table = pd.read_csv(outputs["composition"])
    assert dict(zip(table.component, table.molecules)) == data["model"]["molecular_composition"]
    assert len(Chem.GetMolFrags(model)) == sum(table.molecules)
    assert model.cell.dx * model.cell.dy * model.cell.dz > 0
    np.testing.assert_allclose(table.number_fraction, table.molecules/table.molecules.sum())
    assert table.mass_fraction.sum() == pytest.approx(1.0)


def test_descriptors_smoke(tmp_path, tutorial):
    _, outputs = artifacts(tutorial("forcefield_descriptors", tmp_path))
    scores = pd.read_csv(outputs["statistics"], index_col=0)
    kernels = pd.read_csv(outputs["kernel"], index_col=0)
    settings = json.loads(outputs["settings"].read_text())
    assert list(kernels.index) == ["PE", "PS", "PMMA"]
    assert list(scores.index) == [*kernels.index, "PE:PS = 1:3"]
    assert kernels.shape[1] >= settings["channels"]*settings["centers"]
    assert np.isfinite(kernels.to_numpy()).all()
    assert np.isfinite(scores.to_numpy()).any(axis=1).all()


@pytest.mark.workflow
@pytest.mark.engines
@pytest.mark.parametrize("engine,lesson", [("lammps", "equilibration"), ("gromacs", "gromacs_equilibration")])
def test_equilibrium_tutorial_chain(tmp_path, tutorial, request, engine, lesson):
    executable = request.getfixturevalue(engine+"_exec")
    settings = {"solver_path": executable, "material": "PE", "mpi": 0}
    parent = tutorial(lesson, tmp_path, stage="equilibrate", **settings)
    initial, files = artifacts(parent)
    extended = tutorial(lesson, tmp_path, stage="additional", input_run=str(parent.parent), **settings)
    later, end_files = artifacts(extended)
    prop = tutorial(lesson, tmp_path, stage="properties", input_run=str(extended.parent), **settings)
    final, results = artifacts(prop)
    assert initial["settings"]["backend"] == later["settings"]["backend"] == engine
    assert later["lineage"] and final["lineage"]
    assert files and end_files and results
    assert initial["run_id"] != later["run_id"] != final["run_id"]


@pytest.mark.workflow
@pytest.mark.qm
@pytest.mark.slow
def test_resp_tutorial_artifacts(tmp_path, tutorial, psi4_available):
    from tutorial_common import read_molecule
    _, files = artifacts(tutorial("qm_preparation", tmp_path, material="PE"))
    for role in ("repeat", "terminus"):
        mol = read_molecule(files[role])
        charges = np.array([atom.GetDoubleProp("AtomicCharge") for atom in mol.GetAtoms()])
        assert np.isfinite(charges).all() and abs(charges.sum()) < .001


@pytest.fixture(scope="module")
def equilibrium_inputs(tutorial, tmp_path_factory, request):
    from tests.conftest import _executable

    generated = {}
    root = tmp_path_factory.mktemp("tutorial-inputs")

    def prepare(engine):
        if engine not in generated:
            name = "equilibration" if engine == "lammps" else "gromacs_equilibration"
            exe = _executable(request, engine.upper()+"_EXEC", "lmp" if engine == "lammps" else "gmx")
            settings = {"solver_path": exe, "material": "PE", "mpi": 0}
            parent = tutorial(name, root, stage="equilibrate", **settings)
            generated[engine] = parent, settings
        return generated[engine]
    return prepare


@pytest.mark.workflow
@pytest.mark.engines
@pytest.mark.slow
@pytest.mark.parametrize("engine,lesson,stage,role", [
    ("lammps", "thermal_conductivity", "mp", "cell"),
    ("lammps", "thermal_conductivity", "decomposition", "cell"),
    ("lammps", "thermal_conductivity", "langevin", "cell"),
    ("lammps", "thermal_conductivity", "gk", "kappa_profile"),
    ("lammps", "glass_transition", "tg", "cell"),
    ("lammps", "solubility_parameters", "rerun", "properties"),
    ("lammps", "dielectric_response", "static", "diagnostics"),
    ("lammps", "dielectric_response", "field", "trace"),
    ("lammps", "oriented_structures", "deform", "cell"),
    ("lammps", "oriented_structures", "follow-up", "trace"),
    ("gromacs", "gromacs_properties", "sp", "properties"),
    ("gromacs", "gromacs_properties", "tg", "cell"),
])
def test_md_property_tutorial_artifacts(tmp_path, tutorial, equilibrium_inputs, engine, lesson, stage, role):
    parent, settings = equilibrium_inputs(engine)
    if stage == "follow-up":
        parent = tutorial(lesson, tmp_path, stage="deform", input_run=str(parent.parent), **settings)
    report = tutorial(lesson, tmp_path, stage=stage, input_run=str(parent.parent), **settings)
    data, files = artifacts(report)
    assert role in files and files[role].stat().st_size > 0
    assert data["lineage"]
    if files[role].suffix == ".csv":
        table = pd.read_csv(files[role])
        numeric = table.select_dtypes(include="number")
        assert numeric.size and np.isfinite(numeric.to_numpy()).all()
    if role == "cell":
        from tutorial_common import read_molecule
        mol = read_molecule(files["cell"])
        assert np.isfinite(mol.GetConformer().GetPositions()).all()
        assert mol.cell.volume > 0


@pytest.mark.workflow
@pytest.mark.engines
def test_gromacs_native_tutorial_resume(tmp_path, tutorial, equilibrium_inputs):
    parent, settings = equilibrium_inputs("gromacs")
    # The tutorial requires the exact original work directory. It is already
    # isolated inside a pytest temporary directory.
    work = parent.parent/"work"
    before = sorted(work.rglob("run.cpt"))
    assert before and all(path.stat().st_size for path in before)
    result = tutorial("gromacs_equilibration", tmp_path, stage="resume",
                      resume_dir=str(work), confirm_resume=True, **settings)
    data, files = artifacts(result)
    assert data["stage"] == "resume" and files["cell"].is_file()


@pytest.fixture(scope="module")
def optical_input(tmp_path_factory, tutorial, psi4_available):
    return tutorial("qm_preparation", tmp_path_factory.mktemp("optical-input"), material="PE")


@pytest.mark.parametrize("stage", ["sos", "abbe"])
@pytest.mark.parametrize("mode", ["smoke", "scientific"])
def test_optical_stage_passes_state_options(tmp_path, tutorial, monkeypatch, molecule, stage, mode):
    import optical_properties as lesson
    import radonpy.sim as sim
    from tutorial_common import defaults, plan

    for directory in ("work", "analyze"):
        (tmp_path/directory).mkdir()
    production = tmp_path/"properties.json"
    production.write_text(json.dumps({"check_eq": True, "properties": {"density": .8}}))
    source = tmp_path/"repeat.json"
    parent = tmp_path, {"tutorial_id": "S01"}
    matching = tmp_path, {"tutorial_id": "S02", "settings": {"backend": "lammps"},
                          "diagnostics": {"density_g_cm3": .8, "check_eq": True}}
    monkeypatch.setattr(lesson, "parent_run", lambda *args, **kwargs: matching)
    monkeypatch.setattr(lesson, "artifact", lambda run, role: source if role == "repeat" else production)
    monkeypatch.setattr(lesson, "read_molecule", lambda path: molecule if path == source else pytest.fail(path))
    called = []

    def calculate(name, mol, density, **kwargs):
        called.append((name, mol, density, kwargs))
        (tmp_path/"work"/f"{name}_tddft.json").write_text(json.dumps({"Excitation state 1": {}}))
        return {"refractive_index_sos_486": 1.5, "refractive_index_sos_589": 1.4,
                "refractive_index_sos_656": 1.3, "abbe_number_sos": 2.0}

    monkeypatch.setattr(sim, "qm", SimpleNamespace(
        refractive_index_sos=lambda *a, **kw: calculate("refractive_index_sos", *a, **kw),
        abbe_number_sos=lambda *a, **kw: calculate("abbe_number_sos", *a, **kw)), raising=False)
    options = dict(defaults(lesson.SPEC), mode=mode, stage=stage, material="PE",
                   density=.8 if mode == "smoke" else None,
                   density_run=str(tmp_path) if mode == "scientific" else None)
    details, _ = lesson.execute(options, tmp_path, parent)
    [(name, mol, density, kwargs)] = called
    assert name == ("refractive_index_sos" if stage == "sos" else "abbe_number_sos")
    assert mol is molecule and density == .8 and kwargs["opt"] is False
    assert kwargs["td_method"] == "cam-b3lyp-d3bj"
    settings = plan(lesson.SPEC, options)["settings"]
    assert kwargs["p_state"] == settings["p_state"]
    if stage == "sos":
        assert kwargs["wavelength"] == [486, 589, 656]
    if mode == "smoke":
        assert kwargs["n_state"] == settings["states"] == details["requested_tddft_states"] == 5
        assert kwargs["p_state"] is None
    else:
        assert "n_state" not in kwargs and kwargs["p_state"] == .003
        matching[1]["diagnostics"]["check_eq"] = False
        with pytest.raises(ValueError, match="equilibrium gate"):
            lesson.execute(options, tmp_path, parent)


@pytest.mark.workflow
@pytest.mark.qm
@pytest.mark.slow
@pytest.mark.parametrize("stage,key", [
    ("static", "qm_polarizability"), ("single-point", "qm_total_energy"),
    ("sos", "qm_polarizability_sos_589"), ("abbe", "abbe_number_sos"),
], ids=["static", "single-point", "sos", "abbe"])
def test_optical_tutorial_chain(tmp_path, tutorial, optical_input, stage, key):
    path = tutorial("optical_properties", tmp_path, stage=stage, material="PE",
                    input_run=str(optical_input.parent), density=.8)
    manifest, files = artifacts(path)
    assert manifest["lineage"]
    data = json.loads(files["optical"].read_text())
    if stage == "sos":
        matches = [v for name, v in data.items() if name.startswith(key)]
        assert matches and np.isfinite(matches).all()
    else:
        assert np.isfinite(data[key])
    if stage in ("sos", "abbe"):
        n486, n589, n656 = [data[f"refractive_index_sos_{nm}"] for nm in (486, 589, 656)]
        assert np.isfinite([n486, n589, n656]).all()
        excitations = json.loads(files["excitations"].read_text())
        assert manifest["diagnostics"]["requested_tddft_states"] == 5
        assert len(excitations) == manifest["diagnostics"]["returned_tddft_states"]
        assert 0 < len(excitations) <= 5
        for state in excitations.values():
            assert np.isfinite(float(state["EXCITATION ENERGY"]))
            assert np.isfinite([float(x) for x in state["ELECTRIC DIPOLE TRANSITION MOMENT (LEN)"].split(",")]).all()
        if stage == "abbe":
            assert n486 != n656
            assert data[key] == pytest.approx((n589-1)/(n486-n656), rel=1e-10)

