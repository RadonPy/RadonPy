import os
from pathlib import Path
import shutil

import pytest
from radonpy.core import utils


def pytest_addoption(parser):
    parser.addoption('--require-qm', action='store_true',
                     help='Fail when a selected real QM test lacks Psi4')
    parser.addoption('--require-gpu', action='store_true',
                     help='Fail when a selected GPU test lacks a device or backend')
    parser.addoption('--require-engines', action='store_true',
                     help='Fail instead of skip when either MD engine is absent')


@pytest.fixture
def molecule():
    return utils.JSONToMol(str(Path(__file__).parent/'fixtures/butane_gaff2.json'))


@pytest.fixture
def lammps_exec(request):
    return _executable(request, 'LAMMPS_EXEC', 'lmp')


@pytest.fixture
def gromacs_exec(request):
    return _executable(request, 'GROMACS_EXEC', 'gmx')


def _executable(request, variable, default):
    executable = os.environ.get(variable, default)
    if shutil.which(executable) is None:
        message = 'Missing MD executable: %s=%s' % (variable, executable)
        if request.config.getoption('--require-engines'):
            pytest.fail(message)
        pytest.skip(message)
    return executable


@pytest.fixture
def engines(lammps_exec, gromacs_exec):
    return {'lammps': lammps_exec, 'gromacs': gromacs_exec}

@pytest.fixture
def seeded_random():
    import random
    import numpy as np

    numpy_state = np.random.get_state()
    python_state = random.getstate()
    np.random.seed(7021)
    random.seed(7021)
    try:
        yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


@pytest.fixture
def gpu_required(request):
    import subprocess

    def require(condition, reason):
        if condition:
            return
        message = f'GPU prerequisite: {reason}'
        if request.config.getoption('--require-gpu'):
            pytest.fail(message)
        pytest.skip(message)

    nvidia = shutil.which('nvidia-smi')
    require(nvidia is not None, 'nvidia-smi is unavailable')
    result = subprocess.run([nvidia, '-L'], capture_output=True, text=True, timeout=15)
    require(result.returncode == 0 and 'GPU ' in result.stdout, 'no NVIDIA GPU visible')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') not in ('', '-1'), 'CUDA devices are masked')
    return require


@pytest.fixture(scope="session")
def psi4_available(request):
    import subprocess
    import sys

    probe = subprocess.run([sys.executable, '-c', 'import psi4; print(psi4.__version__)'],
                           capture_output=True, text=True, timeout=25)
    if probe.returncode:
        message = f'Psi4 import failed: {probe.stderr.strip()}'
        if request.config.getoption('--require-qm'):
            pytest.fail(message)
        pytest.skip(message)
    return probe.stdout.strip().splitlines()[-1]

