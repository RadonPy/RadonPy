"""Regression contracts for MD inputs and independently generated signals."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from radonpy.core import poly, utils
from radonpy.sim import helper, md
from radonpy.sim.preset import ef_dp


def test_md_timestep_inherits_or_overrides(molecule):
    assert md.Dynamics(time_step=.25).time_step == .25
    options = md.MD(mol=molecule, time_step=.5)
    options.add_md("nve", 12)
    options.add_md("nvt", 30, time_step=1.)
    assert [stage.time_step for stage in options.wf] == [.5, 1.]
    assert [stage.step for stage in options.wf] == [12, 30]


class AmberTerminalChargeError(TypeError):
    """Known invalid keyword in the Amber terminal-loading branch."""


@pytest.mark.xfail(strict=True, raises=AmberTerminalChargeError, reason="KI-AMBER-TERMINAL-CHARGE")
def test_amber_terminal_loader_produces_molecule():
    templates = Path(poly.__file__).parent/"amino"
    assert all((templates/name).is_file() for name in ("NALA.pdb", "CALA.pdb"))
    try:
        mol = poly.mol_from_amino_residues(["ALA", "ALA"], model="amber")
    except TypeError as exc:
        if "JSONToMol" in str(exc) and "unexpected keyword argument 'charge'" in str(exc):
            raise AmberTerminalChargeError(str(exc)) from exc
        raise
    assert isinstance(mol, Chem.Mol) and mol.GetNumAtoms() > 0


def test_dynamics_diagnostic_reports_if_issue_is_fixed(monkeypatch):
    from tests.repro_known_issues import dynamics_none

    monkeypatch.setattr(md, "Dynamics", lambda time_step: object())
    assert dynamics_none() == ("NOT_REPRODUCED", None)


@pytest.mark.parametrize("fixed", [True, False], ids=["fixed-is-xpass", "different-error-is-fail"])
def test_amber_xfail_only_covers_the_documented_error(tmp_path, fixed):
    root = Path(__file__).resolve().parents[1]
    script = """
import sys
import pytest
from rdkit import Chem
from radonpy.core import poly
def terminal_loader(*args, **kwargs):
    if sys.argv[2] == 'True':
        return Chem.MolFromSmiles('CC')
    raise TypeError('independent terminal loader failure')
poly.mol_from_amino_residues = terminal_loader
raise SystemExit(pytest.main(['-q', '-p', 'no:cacheprovider', sys.argv[1]]))
"""
    node = str(Path(__file__).resolve())+"::test_amber_terminal_loader_produces_molecule"
    result = subprocess.run([sys.executable, "-c", script, node, str(fixed)], cwd=tmp_path,
                            env=dict(os.environ, PYTHONPATH=str(root)), capture_output=True,
                            text=True, timeout=40)
    assert result.returncode == 1, result.stdout+result.stderr
    expected = "[XPASS(strict)] KI-AMBER-TERMINAL-CHARGE" if fixed else "TypeError: independent terminal loader failure"
    assert expected in result.stdout


def test_electric_response_phase_and_si_conversion(molecule, tmp_path):
    f, amplitude, phase = 5e12, .024, .53
    time = np.linspace(0, 1000, 201)
    displacement = amplitude*np.cos(2*np.pi*f*time*1e-15 - phase)
    job = ef_dp.further_Additional(molecule, work_dir=str(tmp_path), freq=f, process="dp", evalue=.05)
    obtained = job.fitting(time, displacement)
    np.testing.assert_allclose(obtained, (amplitude, phase), rtol=1e-8)
    expected = amplitude/(.05*1e10*8.8541878128e-12)
    np.testing.assert_allclose(job.complex_permittivity(8.8541878128e-12, *obtained),
                               [expected*np.cos(phase), expected*np.sin(phase), np.tan(phase)], rtol=1e-8)


def test_io_csv_priority_and_append(tmp_path):
    share = tmp_path/"analyze"
    share.mkdir()
    io = helper.IO_Helper(str(tmp_path), str(share))
    for priority, path in enumerate((tmp_path/"input_data.csv", share/"input_data.csv", share/"results.csv")):
        pd.DataFrame([{"DBID": "case", "density": .9+priority/10, "temp": 300.}]).set_index("DBID").to_csv(path)
        actual = io.load_md_csv({"DBID": "case", "temp": 320., "copoly_ratio_list": 1.})
        assert actual["density"] == pytest.approx(.9+priority/10)
        assert actual["temp"] == 320. and actual["DBID"] == "case"
    actual["tg"] = 325.
    io.output_md_data(actual)
    result = pd.read_csv(share/"results.csv").iloc[0].to_dict()
    for key, value in actual.items():
        assert result[key] == value
    backup, = share.glob("results_*.csv")
    assert "tg" not in pd.read_csv(backup).columns


def test_explicit_checkpoint_has_priority(molecule, tmp_path):
    first = tmp_path/"eq3_last.json"
    latest = tmp_path/"eq4_last.json"
    molecule.SetProp("tag", "older")
    utils.MolToJSON(molecule, str(first))
    molecule.SetProp("tag", "latest")
    utils.MolToJSON(molecule, str(latest))
    io = helper.IO_Helper(str(tmp_path), str(tmp_path))
    assert io.load_md_obj().GetProp("tag") == "latest"
    assert io.load_md_obj(rst_json_file=first.name).GetProp("tag") == "older"


def test_monomer_templates_and_mixed_index(tmp_path):
    templates = tmp_path/"templates"
    templates.mkdir()
    io = helper.IO_Helper(str(tmp_path), str(tmp_path))
    for name, smiles, polar, mass in (("A", "*CC*", 4., 28.), ("B", "*CO*", 7., 30.)):
        mol = utils.mol_from_smiles(smiles)
        mol.SetProp("fixture_id", name)
        utils.MolToJSON(mol, str(templates/f"monomer_{name}.json"))
        pd.DataFrame([{"monomer_ID": name, "smiles": smiles, "qm_polarizability": polar,
                       "mol_weight": mass}]).set_index("monomer_ID").to_csv(templates/f"monomer_{name}_data.csv")
    run = {"DBID": "mixture", "monomer_ID": "B,A", "copoly_ratio_list": "3,1", "density": .9}
    data = io.load_monomer_csv(str(templates), data_dict=run.copy())
    mols = io.load_monomer_obj(str(templates), data_dict=data)
    assert [mol.GetProp("fixture_id") for mol in mols] == ["B", "A"]
    assert (data["smiles_1"], data["smiles_2"]) == ("*CO*", "*CC*")
    io.output_md_data(data)
    phi = (4*np.pi/3)*.9*6.02214076e23*1e-24*(3*7.+4.)/(3*30.+28.)
    result = pd.read_csv(tmp_path/"results.csv").iloc[0]
    assert result["refractive_index"] == pytest.approx(np.sqrt((1+2*phi)/(1-phi)), rel=1e-8)
    assert result["DBID"] == "mixture"


@pytest.mark.parametrize("bad", ["missing", "header-only"])
def test_io_missing_or_empty_md_csv(tmp_path, bad):
    if bad == "header-only":
        (tmp_path/"input_data.csv").write_text("DBID,density\n")
    io = helper.IO_Helper(str(tmp_path), str(tmp_path))
    with pytest.raises(FileNotFoundError if bad == "missing" else IndexError):
        io.load_md_csv({"DBID": "case"})
