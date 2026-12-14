import json
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest
from rdkit import Chem
from scipy import constants

ENERGIES = (.21, .32)
DIPOLES = ([.4, -.2, .3], [.1, .35, .27])


@pytest.fixture
def calc():
    from radonpy.core import calc as core_calc

    return core_calc


def index_oracle(alpha, density, mass, ratio):
    phi = (4*np.pi/3)*density*6.02214076e23*1e-24*np.dot(np.atleast_1d(alpha), ratio)/np.dot(np.atleast_1d(mass), ratio)
    return np.sqrt((1+2*phi)/(1-phi))


@pytest.mark.parametrize("container", [list, np.array])
def test_mixture_lorentz_lorenz(calc, container):
    alpha, mass, ratio = map(container, ([3., 5., 8.], [28., 60., 101.], [1., 2., 4.]))
    expected = index_oracle(alpha, .9, mass, ratio)
    assert calc.refractive_index(alpha, .9, mass, ratio) == pytest.approx(expected, rel=1e-8)
    assert calc.refractive_index(alpha[::-1], .9, mass[::-1], ratio[::-1]) == pytest.approx(expected, rel=1e-8)
    assert calc.refractive_index(alpha, .9, mass, container([2, 4, 8])) == pytest.approx(expected, rel=1e-8)


def test_index_scalar_and_zero_limits(calc):
    assert calc.refractive_index(5., 1.2, 100.) == pytest.approx(index_oracle(5., 1.2, 100., [1]), rel=1e-8)
    assert calc.refractive_index(0., 1.2, 100.) == pytest.approx(1.)
    assert calc.refractive_index(5., 0., 100.) == pytest.approx(1.)


def states(multiplier=1.):
    return [{"EXCITATION ENERGY": e, "ELECTRIC DIPOLE TRANSITION MOMENT (LEN)": [multiplier*x for x in mu],
             "ELECTRIC DIPOLE TRANSITION MOMENT (VEL)": [0, 0, 0],
             "MAGNETIC DIPOLE TRANSITION MOMENT": [0, 0, 0],
             **{f"{side} EIGENVECTOR {spin}": [] for side in ("RIGHT", "LEFT") for spin in ("ALPHA", "BETA")}}
            for e, mu in zip(ENERGIES, DIPOLES)]


def tensor_oracle(wavelength, multiplier=1.):
    photon = 0 if wavelength is None else constants.h*constants.c/(wavelength*1e-9*constants.physical_constants["Hartree energy"][0])
    bohr_cubed = (constants.physical_constants["Bohr radius"][0]*1e10)**3
    return sum((np.outer(mu, mu)*(1/(e-photon)+1/(e+photon)) for e, mu in zip(ENERGIES, DIPOLES))) * bohr_cubed * multiplier**2


@pytest.mark.parametrize("wavelength", [None, 486, 589, 656])
def test_sos_tensor(qm, wavelength):
    value, tensor = qm.polar_sos(states(), wavelength)
    expected = tensor_oracle(wavelength)
    np.testing.assert_allclose(tensor, expected, rtol=1e-6, atol=1e-9)
    np.testing.assert_array_equal(tensor, tensor.T)
    assert value == pytest.approx(np.trace(expected)/3, rel=1e-6)


@pytest.fixture
def qm(calc):
    # Load calc's optional QM bindings before installing the temporary solver.
    name = "radonpy.sim._optical_test_qm"
    source = Path(__file__).resolve().parents[1]/"radonpy/sim/qm.py"
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    solver = ModuleType("radonpy.sim.qm_wrapper")

    def unexpected_solver(*args, **kwargs):
        pytest.fail("Optical test unexpectedly requested a real solver")

    solver.QMw = unexpected_solver
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, solver.__name__, solver)
        patch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
    assert Path(module.__file__).resolve() == source
    return module


@pytest.mark.parametrize("preloaded", [False, True])
def test_optical_loader_restores_import_state(request, monkeypatch, preloaded):
    import radonpy.sim as sim

    names = ("qm", "qm_wrapper", "_optical_test_qm")
    if preloaded:
        for name in names[:2]:
            module = ModuleType(f"radonpy.sim.{name}")
            monkeypatch.setitem(sys.modules, module.__name__, module)
            monkeypatch.setattr(sim, name, module, raising=False)
    before = [(getattr(sim, name, None), sys.modules.get(f"radonpy.sim.{name}")) for name in names]
    assert request.getfixturevalue("qm").__name__ == "radonpy.sim._optical_test_qm"
    assert before == [(getattr(sim, name, None), sys.modules.get(f"radonpy.sim.{name}")) for name in names]


@pytest.fixture
def fake_qmw(qm, monkeypatch):
    calls = []

    class Solver:
        def __init__(self, mol, **args):
            self.mol = mol
            self.error_flag = False
            calls.append(("init", args))

        def optimize(self, **args):
            self.error_flag = self.mol.HasProp("failed")
            calls.append(("optimize", args))

        def tddft(self, **args):
            calls.append(("tddft", args, self.method, self.basis))
            return states(1.4 if self.mol.GetNumAtoms() == 3 else 1.)

    monkeypatch.setattr(qm, "QMw", Solver)
    return calls


def index_for(wavelength):
    return index_oracle([np.trace(tensor_oracle(wavelength, factor))/3 for factor in (1., 1.4)],
                        .8, [24.022, 36.033], [2, 3])


@pytest.mark.parametrize("wavelength", [None, 589, [656,589,486], [None,589]])
def test_sos_mixture_wavelength_mapping(qm, fake_qmw, wavelength):
    mols = [Chem.MolFromSmiles(s) for s in ("CC", "CCC")]
    result = qm.refractive_index_sos(mols, .8, ratio=[2, 3], wavelength=wavelength, opt=False, td_output=None)
    for wave in wavelength if isinstance(wavelength, list) else [wavelength]:
        key = "refractive_index_sos" + ("" if wave is None else f"_{wave}")
        assert result[key] == pytest.approx(index_for(wave), rel=1e-6)
    assert [item[0] for item in fake_qmw] == ["init", "tddft"]*2


def test_abbe_independent_wavelengths(qm, fake_qmw):
    result = qm.abbe_number_sos([Chem.MolFromSmiles("CC"), Chem.MolFromSmiles("CCC")],
                                .8, ratio=[2, 3], opt=False, td_output=None)
    expected = (index_for(589)-1)/(index_for(486)-index_for(656))
    assert result["abbe_number_sos"] == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("destination", ["cwd", "work", "save", "disabled"])
def test_sos_json_destination(qm, tmp_path, monkeypatch, fake_qmw, destination):
    monkeypatch.chdir(tmp_path)
    work, save = tmp_path/"work", tmp_path/"save"
    work.mkdir()
    save.mkdir()
    kwargs = {}
    if destination in ("work", "save"):
        kwargs["work_dir"] = str(work)
    if destination == "save":
        kwargs["save_dir"] = str(save)
    if destination == "disabled":
        kwargs["td_output"] = None
    result = qm.polarizability_sos(Chem.MolFromSmiles("CC"), opt=False, wavelength=[None, 589],
                                  total_charge=0, total_multiplicity=1, omp=1, **kwargs)
    assert result["qm_polarizability_sos_589_xy"] == pytest.approx(tensor_oracle(589)[0, 1], rel=1e-6)
    assert fake_qmw[0][1]["charge"] == 0 and fake_qmw[0][1]["multiplicity"] == 1
    assert fake_qmw[0][1]["omp"] == 1
    assert fake_qmw[1][0] == "tddft" and fake_qmw[1][2] == "cam-b3lyp-d3bj"
    if destination == "disabled":
        assert list(tmp_path.rglob("*.json")) == []
        return
    expected = {"cwd": tmp_path, "work": work, "save": save}[destination] / "polarizability_sos_tddft.json"
    assert list(tmp_path.rglob("*.json")) == [expected]
    payload = json.loads(expected.read_text())
    assert tuple(payload) == ("Excitation state 1", "Excitation state 2")
    for i, state in enumerate(payload.values()):
        assert state["EXCITATION ENERGY"] == ENERGIES[i]
        assert list(map(float, state["ELECTRIC DIPOLE TRANSITION MOMENT (LEN)"].split(","))) == DIPOLES[i]


def test_sos_failed_optimization_does_not_start_tddft(qm, fake_qmw, tmp_path):
    mol = Chem.MolFromSmiles("CC")
    mol.SetBoolProp("failed", True)
    assert qm.polarizability_sos(mol, work_dir=tmp_path, opt=True) == {}
    assert [call[0] for call in fake_qmw] == ["init", "optimize"]
    assert list(tmp_path.iterdir()) == []

