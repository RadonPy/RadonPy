import json
import ast
import email
import os
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.packaging


@pytest.fixture(scope='session')
def distributions(tmp_path_factory):
    work = tmp_path_factory.mktemp('distribution')
    source = work / 'source'
    source.mkdir()
    for name in ('radonpy', 'README.md', 'LICENSE', 'requirements.txt', 'MANIFEST.in', 'setup.py', 'pyproject.toml'):
        path = ROOT / name
        if path.is_dir():
            shutil.copytree(path, source/name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        else:
            shutil.copy2(path, source/name)
    out = work / 'dist'
    result = subprocess.run([sys.executable, '-m', 'build', '--outdir', str(out)], cwd=source, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    return work, next(out.glob('*.whl')), next(out.glob('*.tar.gz'))


def test_package_data_and_source(distributions):
    _, wheel, sdist = distributions
    patterns = ('*.py', 'ff/ff_dat/*.json', 'core/amino/*.pdb', 'core/ter/*.json', 'core/amino_gaff2/*.json', 'core/amino_gaff2/*.csv')
    files = set((ROOT/'radonpy').rglob('*.py')) | {p for pattern in patterns[1:] for p in (ROOT/'radonpy').glob(pattern)}
    expected = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in files}
    assert expected
    with zipfile.ZipFile(wheel) as z, tarfile.open(sdist) as t:
        wheel_data = {name: z.read(name) for name in expected if name in z.namelist()}
        members = {m.name.split('/', 1)[1]: m for m in t.getmembers() if '/' in m.name and m.isfile()}
        source_data = {name: t.extractfile(members[name]).read() for name in expected if name in members}
    assert wheel_data == expected
    assert source_data == expected


def test_wheel_install_and_metadata(distributions):
    work, wheel, sdist = distributions
    venv = work/'venv'
    subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', str(venv)], check=True, timeout=120)
    python = venv/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    subprocess.run([str(python), '-m', 'pip', 'install', '--no-deps', str(wheel)], check=True, timeout=120, capture_output=True, text=True)
    code = """
import compileall
from pathlib import Path
import sys
import radonpy
from radonpy.core import calc, poly
from radonpy.ff.gaff2 import GAFF2
package = Path(radonpy.__file__).resolve().parent
assert package.is_relative_to(Path(sys.prefix).resolve())
peptide = poly.mol_from_amino_residues(['ALA', 'ALA', 'ALA'], model='gaff2')
assert peptide.GetNumAtoms() > 20 and peptide.GetNumBonds() >= peptide.GetNumAtoms() - 1
assert calc.mol_mass(peptide) > 200
assert calc.angle_vec([1, 0, 0], [0, 1, 0]) == 90
assert GAFF2().param.pt
assert compileall.compile_dir(package, quiet=1)
print(package)
"""
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    result = subprocess.run([str(python), '-I', '-c', code], cwd=work, env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert str(venv) in result.stdout


def test_declared_distribution_metadata(distributions):
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    _, wheel, sdist = distributions
    project = tomllib.loads((ROOT/'pyproject.toml').read_text())['project']
    tree = ast.parse((ROOT/'radonpy/__init__.py').read_text())
    version = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == '__version__' for t in node.targets))
    requirements = {Requirement(r) for r in project['dependencies']}
    for extra, dependencies in project.get('optional-dependencies', {}).items():
        for dependency in dependencies:
            req = Requirement(dependency)
            marker = f'({req.marker}) and ' if req.marker else ''
            base = dependency.split(';')[0]
            requirements.add(Requirement(f'{base}; {marker}extra == "{canonicalize_name(extra)}"'))
    with zipfile.ZipFile(wheel) as archive:
        name = next(p for p in archive.namelist() if p.endswith('.dist-info/METADATA'))
        wheel_metadata = email.message_from_bytes(archive.read(name))
    with tarfile.open(sdist) as archive:
        member = next(m for m in archive.getmembers() if m.name.count('/') == 1 and m.name.endswith('/PKG-INFO'))
        sdist_metadata = email.message_from_bytes(archive.extractfile(member).read())
    for metadata in (wheel_metadata, sdist_metadata):
        assert canonicalize_name(metadata['Name']) == canonicalize_name(project['name'])
        assert metadata['Version'] == version
        assert metadata['Requires-Python'] == project['requires-python']
        assert metadata['License-Expression'] == project['license']
        assert metadata.get_all('License-File') == project['license-files']
        assert {Requirement(r) for r in metadata.get_all('Requires-Dist')} == requirements
        assert set(metadata.get_all('Provides-Extra', [])) == set(project.get('optional-dependencies', {}))


def test_twine_checks_distributions(distributions):
    _, wheel, sdist = distributions
    check = subprocess.run([sys.executable, '-m', 'twine', 'check', str(wheel), str(sdist)], capture_output=True, text=True, timeout=120)
    assert check.returncode == 0, check.stdout + check.stderr





def test_build_wheel_from_sdist(distributions):
    work, _, sdist = distributions
    unpack = work/'unpacked'
    unpack.mkdir()
    with tarfile.open(sdist) as archive:
        archive.extractall(unpack, filter='data')
    source = next(unpack.iterdir())
    result = subprocess.run([sys.executable, '-m', 'build', '--wheel', '--outdir', str(work/'rebuilt')], cwd=source, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    assert list((work/'rebuilt').glob('*.whl'))
