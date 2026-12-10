"""Generate Green–Kubo inputs without starting an external process."""
import re

import pytest

from radonpy.sim import lammps
from radonpy.sim.preset import tc


@pytest.fixture(autouse=True)
def prohibit_engine(monkeypatch):
    original = lammps.LAMMPS.__init__

    def no_package_check(self, *args, **kwargs):
        original(self, *args, **kwargs, check_lammps_package=False)

    monkeypatch.setattr(lammps.LAMMPS, "__init__", no_package_check)


@pytest.fixture
def pe_cell(monkeypatch, seeded_random):
    from rdkit import Chem
    from rdkit.Chem import EnumerateStereoisomers, rdMolInterchange
    from radonpy.core import calc, poly, utils
    from radonpy.ff.gaff2_mod import GAFF2_mod

    monkeypatch.setattr(Chem, "EnumerateStereoisomers", EnumerateStereoisomers, raising=False)
    monkeypatch.setattr(Chem, "rdMolInterchange", rdMolInterchange, raising=False)
    repeat = utils.mol_from_smiles("*CC*")
    end = utils.mol_from_smiles("*C")
    chain = poly.polymerize_rw(repeat, 6, ter1=end, ter2=end, rollback_shaking=False, retry_opt_step=0)
    assert GAFF2_mod().ff_assign(chain)
    calc.assign_charges(chain, charge="gasteiger", opt=False)
    return poly.amorphous_cell(chain, 4, density=0.035, mp=0)


@pytest.mark.parametrize("kwargs,cutoffs", [({}, (8., 12.)),
                                            ({"pair_style": "lj/charmm/coul/charmm",
                                              "cutoff_in": 7., "cutoff_out": 11.}, (7., 11.))])
def test_gk_input_uses_finite_switching(pe_cell, tmp_path, kwargs, cutoffs):
    pe_cell.SetProp("pair_style", "lj")
    job = tc.EMD_GK(pe_cell, work_dir=str(tmp_path), **kwargs)
    job.make_lammps_input(step=2000, hfcorrlen=100)
    lines = (tmp_path / job.in_file).read_text(encoding="utf-8")
    commands = [line.split() for line in lines.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    variables = {line[1]: line[3] for line in commands if line[0] == "variable" and len(line) >= 4}
    assert variables["pairst"] == "lj/charmm/coul/charmm"
    assert (float(variables["cutoff1"]), float(variables["cutoff2"])) == cutoffs
    assert ["pair_style", "${pairst}", "${cutoff1}", "${cutoff2}"] in commands
    assert ["pair_modify", "mix", "arithmetic"] in commands
    assert ["special_bonds", "amber"] in commands
    assert not any(parts[0] == "kspace_style" for parts in commands)
    assert re.search(r"compute\s+kpStress\s+all\s+centroid/stress/atom NULL virial", lines)
    assert "Pair Coeffs" in (tmp_path / job.dat_file).read_text(encoding="utf-8")
    assert pe_cell.GetProp("pair_style") == "lj"


@pytest.mark.parametrize("kwargs", [{"pair_style": "lj/charmm/coul/long"}, {"pair_style": "lj/charmm/coul/cut"},
                                    {"cutoff_in": float("nan")}, {"cutoff_out": float("inf")},
                                    {"cutoff_in": 12.}, {"cutoff_in": -1.}, {"cutoff_in": True}])
def test_gk_invalid_settings_write_no_input(molecule, tmp_path, kwargs):
    job = tc.EMD_GK(molecule, work_dir=str(tmp_path), **kwargs)
    with pytest.raises(ValueError, match="EMD_GK requires"):
        job.make_lammps_input()
    assert not (tmp_path / job.in_file).exists()
