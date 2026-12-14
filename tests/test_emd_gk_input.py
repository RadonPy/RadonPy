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

@pytest.mark.parametrize("kokkos", [False, True])
def test_gk_disables_unsupported_accelerators(pe_cell, tmp_path, monkeypatch, kokkos):
    from types import SimpleNamespace

    job = tc.EMD_GK(pe_cell, work_dir=str(tmp_path))
    original = lammps.LAMMPS
    def capture(solver, **kwargs):
        assert kwargs["intel"] == "off"
        if kokkos:
            assert kwargs["gpu"] == kwargs["omp"] == 0
            assert solver.kokkos == "off"
        else:
            assert kwargs["omp"] == 2
        return SimpleNamespace(returncode=91)
    monkeypatch.setattr(original, "_use_kokkos", lambda self, gpu: kokkos)
    monkeypatch.setattr(original, "exec", capture)
    from radonpy.core.utils import RadonPyError
    with pytest.raises(RadonPyError, match="Error termination"):
        job.exec(step=2000, hfcorrlen=100, omp=2, gpu=int(kokkos), intel="on")


@pytest.mark.engines
def test_gk_short_native_correlation(pe_cell, tmp_path, lammps_exec):
    import numpy as np

    job = tc.EMD_GK(pe_cell, work_dir=str(tmp_path), solver_path=lammps_exec, no_traj=True)
    result = job.exec(step=2000, time_step=.2, hfsample=5, hfcorrlen=100, omp=0, mpi=0)
    assert result.GetNumAtoms() == pe_cell.GetNumAtoms()
    assert np.isfinite(result.GetConformer().GetPositions()).all()
    assert (tmp_path/job.log_file).stat().st_size > 0
    raw = np.loadtxt(tmp_path/job.kappa_file, ndmin=2)
    assert len(raw) >= 2 and raw.shape[1] == 5
    assert np.isfinite(raw).all()
    correlation = job.analyze().read_ave(str(tmp_path/job.autocorr_file))
    assert len(correlation) >= 100 and np.isfinite(correlation.to_numpy()).all()
    end_step, last_window = list(correlation.groupby(level="Timestep"))[-1]
    assert int(end_step) == raw[-1, 0]
    lag_fs = last_window["TimeDelta"].to_numpy()*.2
    values = last_window.iloc[:, -3:].to_numpy()
    integrated = np.sum((values[1:]+values[:-1])/2*np.diff(lag_fs)[:, None], axis=0)
    # Convert kcal/mol to J per molecule and (fs Å) to (s m).
    scale = (4184/6.02214076e23)**2 / (1e-25 * 300**2 * result.cell.volume * 1.380649e-23)
    np.testing.assert_allclose(raw[-1, 1:4], scale*integrated, rtol=2e-5, atol=1e-10)
    np.testing.assert_allclose(raw[:, 4], raw[:, 1:4].mean(axis=1), rtol=2e-5, atol=1e-8)
