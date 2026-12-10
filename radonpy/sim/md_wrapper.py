#  Copyright (c) 2025. RadonPy developers. All rights reserved.
#  Use of this source code is governed by a BSD-3-style
#  license that can be found in the LICENSE file.

# ******************************************************************************
# sim.md_wrapper module
# ******************************************************************************

"""Select the runner and analyzer for a named molecular dynamics backend."""
from ..core import utils
from . import lammps

# The GROMACS executable is checked when running, not when importing RadonPy.
from . import gromacs
gromacs_avail = True


__version__ = '1.0b1'


def MD_solver(md_solver='lammps', work_dir=None, solver_path=None, **kwargs):
    """Construct the runner for the requested molecular dynamics backend.

    Parameters
    ----------
    md_solver : {'lammps', 'gromacs'}
        Backend name, compared case-insensitively. Default is ``'lammps'``.
    work_dir : str or None
        Directory for working files. Default is ``None``.
    solver_path : str or None
        Executable path override. None uses the selected backend's configured
        executable. Default is ``None``.
    **kwargs : dict
        Options forwarded to the selected constructor. Both accept idx for
        indexed filenames. LAMMPS also reads dat_file, input_file, output_file,
        and kokkos.

    Returns
    -------
    lammps.LAMMPS or gromacs.Gromacs
        Runner configured for the requested backend.

    Raises
    ------
    ValueError
        If the backend name is unknown.
    core.utils.RadonPyError
        If GROMACS is requested while its backend is marked unavailable.

    Notes
    -----
    LAMMPS can probe the executable when checking packages during construction.
    GROMACS does not check for its executable until an engine command is
    invoked.
    """
    md_solver = md_solver.lower()

    if md_solver == 'lammps':
        return lammps.LAMMPS(work_dir=work_dir, solver_path=solver_path, **kwargs)
            
    elif md_solver == 'gromacs':
        if gromacs_avail:
            return gromacs.Gromacs(work_dir=work_dir, solver_path=solver_path, **kwargs)
        else:
            utils.radon_print('Gromacs is not available.', level=3)
    else:
        raise ValueError('Unknown MD solver: %s' % md_solver)



def MD_analyzer(md_analyzer='lammps', **kwargs):
    """Construct the analyzer for the requested molecular dynamics backend.

    Parameters
    ----------
    md_analyzer : {'lammps', 'gromacs'}
        Backend name, compared case-insensitively. Default is ``'lammps'``.
    **kwargs : dict
        Arguments forwarded to the selected analyzer, including log_file,
        ignore_log, and output paths accepted by lammps.Analyze.

    Returns
    -------
    lammps.Analyze or gromacs.Analyze
        Analyzer for the selected log format.

    Raises
    ------
    ValueError
        If the backend name is unknown.
    core.utils.RadonPyError
        If GROMACS is requested while its backend is marked unavailable.

    Notes
    -----
    GROMACS analysis reads the backend's tabular log through the inherited
    analysis interface.
    """
    md_analyzer = md_analyzer.lower()

    if md_analyzer == 'lammps':
        return lammps.Analyze(**kwargs)
            
    elif md_analyzer == 'gromacs':
        if gromacs_avail:
            return gromacs.Analyze(**kwargs)
        else:
            utils.radon_print('Gromacs is not available.', level=3)
    else:
        raise ValueError('Unknown MD analyzer: %s' % md_analyzer)
