# Installation

Use Linux or WSL2. Within WSL2, put active simulations on a Linux filesystem when possible and use executables built for Linux. Conda is the recommended environment manager. Use a new environment so that binary packages come from a consistent channel.

| Component | Supported version policy | Recommended for new calculations |
| --- | --- | --- |
| Python | 3.9 and later | 3.14 |
| LAMMPS | 3 Mar 2020 and later, with workflow-specific packages | 30 Sep 2026, built from source |
| GROMACS | Supported alternative for the features in the backend table | 2026.4 |
| Psi4 | 1.4 and later, with method-specific dependencies | 1.11 |

The support policy gives a version floor for LAMMPS and Psi4. For example, an older LAMMPS may lack packages or fixes needed by an individual workflow, and available Psi4 methods and dispersion interfaces vary by release. The examples identify the workflow and environment checked. Full backend coverage and numerical comparisons are separate from these smoke tests. See the [backend support table](user_guide/backend_support.md).

## Scientific environment with LAMMPS and Psi4

This is the recommended environment for typical RadonPy molecular simulation workflows, including polymer preparation, QM calculations, and molecular dynamics simulations with LAMMPS. Use conda-forge for compiled Python dependencies. Install QM components before installing RadonPy with the environment's `python -m pip`. The dry run below checks whether the requested combination can resolve for your platform. Read the solver output before repeating without `--dry-run`.

```bash
conda create --dry-run -n radonpy-science -c conda-forge --override-channels \
  --strict-channel-priority python=3.14 psi4=1.11 resp dftd3-python \
  numpy pandas scipy psutil matplotlib rdkit mdtraj pip
```

If the dry run succeeds, create and activate the environment:

```bash
conda create -n radonpy-science -c conda-forge --override-channels \
  --strict-channel-priority python=3.14 psi4=1.11 resp dftd3-python \
  numpy pandas scipy psutil matplotlib rdkit mdtraj pip
conda activate radonpy-science
```

PyPI installation of RadonPy does not install Psi4. The older environment files in the source tree describe earlier configurations. Use the version policy above when preparing a new environment.

### Install RadonPy

Choose one source for RadonPy. From the root of this 1.0b2.post1 source checkout, run `python -m pip install .`. With the matching local wheel, run `python -m pip install ./dist/radonpy_pypi-1.0b2.post1-py3-none-any.whl`. To install whichever release PyPI currently serves, run `python -m pip install radonpy-pypi==1.0b2.post1` and compare the installed version with this guide. The distribution name is `radonpy-pypi` and the import name is `radonpy`. Run the following from outside the checkout to check the installed package, since a same-named source directory can take priority.

```bash
python -m pip check
python -c 'import sys, radonpy; print(sys.version); print(radonpy.__version__, radonpy.__file__)'
```

### Set up LAMMPS

Build or select the [LAMMPS executable](user_guide/lammps.md) and follow the setup and smoke test instructions on that page.

### Check Psi4

First run `python -c 'import psi4; print(psi4.__version__)'`. In a fresh scratch directory, use a small HF calculation to distinguish a working Python import from a working calculation.

```bash
python - <<'PY'
import math
import psi4

psi4.set_memory("500 MB")
psi4.set_num_threads(1)
molecule = psi4.geometry("0 1\nH\nH 1 0.74")
assert math.isfinite(psi4.energy("hf/sto-3g", molecule=molecule))
PY
```

RadonPy QM wrappers accept memory in MB and an OpenMP thread count. Keep the RadonPy work directory for retained input and results and use a suitable scratch directory for temporary files. Check `resp` for RESP workflows and dispersion support such as `dftd3-python` for methods that request it. An HF smoke test does not exercise these dependencies, optimization, or TD-DFT. See [molecular preparation](user_guide/molecular_preparation.md).

The wrapper has version-specific optimization behavior. For example, with Psi4 earlier than 1.8 it adjusts the optimization controls when it detects a linear angle. Select and validate the method and options for your installed release.

## Structure and informatics environment

Choose this lighter environment if you only need structure construction or materials informatics without external MD or QM calculations. Run from a shell with conda available. The following commands select Python 3.14 and install binary numerical dependencies from conda-forge.

```bash
conda create -n radonpy -c conda-forge --override-channels --strict-channel-priority \
  python=3.14 pip numpy pandas scipy psutil matplotlib rdkit mdtraj
conda activate radonpy
```

Install RadonPy and check the installed package using the steps in **Install RadonPy** above.

The base dependencies are NumPy, pandas, SciPy, psutil, Matplotlib, RDKit and MDTraj. Install the optional `lammps`, `biopolymers` or `minepy` extra only for the corresponding use case. Structure construction, Gasteiger charges, and force-field descriptors can run without an external MD or QM executable. Try the [first structure](getting_started/first_structure.md) as an end-to-end check.

## Scientific environment with GROMACS (Optional)

Install GROMACS 2026.4 as an external executable. Psi4 is needed only if the chosen workflow generates QM properties or charges. Use the conda environment setup from the LAMMPS and Psi4 section for QM-dependent workflows, or the structure and informatics environment for workflows that do not require Psi4. Install RadonPy as described above; the LAMMPS executable is not required for GROMACS-only workflows. GPU support is optional. Follow the [GROMACS setup and smoke test](user_guide/gromacs.md) and check model, thermostat, barostat and preset compatibility before switching an existing workflow.

## Installation of Jupyter notebook (Optional)

In the Getting Started and Tutorials of this site, Jupyter Notebook is used to run the RadonPy code. Optionally, you can install Jupyter Notebook using the following command.

```bash
# Activate the environment used for your RadonPy calculations.
conda activate radonpy-science
# For the structure and informatics environment, use: conda activate radonpy

conda install -c conda-forge \
    --strict-channel-priority jupyterlab ipykernel

python -m ipykernel install --user \
    --name radonpy \
    --display-name "Python (RadonPy)"

jupyter lab
```

If you maintain multiple RadonPy environments, use distinct kernel names and display names to avoid replacing an existing kernel registration.

## Tested configurations

The examples were checked on WSL2 Ubuntu 26.04.1 with Python 3.14.7 and the RadonPy 1.0b2 source tree. Refer to the individual example pages for engine build and tested scope. The docs-only environment uses Python 3.12 and fixed documentation dependencies. It is separate from all three scientific installation paths.

The minimal and scientific conda package plans both resolved on Linux x86-64. The scientific plan selected Python 3.14.10 and Psi4 1.11. The short calculations used the pre-existing Python 3.14.7 environment. The Psi4 check ran HF/STO-3G with one thread.

- [Conda channel management](https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-channels.html)
- [Psi4 installation](https://psicode.org/psi4manual/master/build_obtaining.html)
- [Psi4 dispersion dependencies](https://psicode.org/psi4manual/master/dftd3.html)
