#  Copyright (c) 2025. RadonPy developers. All rights reserved.
#  Use of this source code is governed by a BSD-3-style
#  license that can be found in the LICENSE file.

# ******************************************************************************
# sim.qm_wrapper module
# ******************************************************************************

"""Select a quantum chemistry wrapper for a requested solver."""
from ..core import utils
from .psi4_wrapper import Psi4w

# Try to load unpublished modules
try:
    from ..dev.sim.ntchem_wrapper import NTChemw
    ntchem_avail = True
except ImportError:
    ntchem_avail = False

try:
    from ..dev.sim.nwchem_wrapper import NWChemw
    nwchem_avail = True
except ImportError:
    nwchem_avail = False

__version__ = '1.0b1'



def QMw(mol, confId=0, work_dir=None, tmp_dir=None, name=None, qm_solver='psi4', **kwargs):

    """Construct the selected quantum chemistry wrapper.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    confId : int
        RDKit conformer ID. Default is ``0``.
    work_dir : str or None
        Directory for working files. Default is ``None``.
    tmp_dir : str or None
        Directory for temporary files. Default is ``None``.
    name : str or None
        Base name for the wrapper's files. Default is ``None``.
    qm_solver : str
        Case-insensitive solver selector. Values ntchem and nwchem request
        their optional wrappers. Other values select Psi4. Default is
        ``'psi4'``.
    **kwargs : dict
        Options passed to the selected wrapper constructor. For Psi4, see Psi4w
        for memory, threads, charge, multiplicity, method, basis, and SCF
        settings.

    Returns
    -------
    Psi4w, NTChemw or NWChemw
        Wrapper from the selected branch. The ntchem and nwchem branches
        require their optional modules.

    Raises
    ------
    core.utils.RadonPyError
        If a requested optional NTChem or NWChem wrapper is unavailable.
    """
    qm_solver = qm_solver.lower()

    if qm_solver == 'ntchem':
        if ntchem_avail:
            return NTChemw(mol, confId=confId, work_dir=work_dir, tmp_dir=tmp_dir,
                           name=name, **kwargs)
        else:
            utils.radon_print('NTChem is not available.', level=3)

    elif qm_solver == 'nwchem':
        if nwchem_avail:
            return NWChemw(mol, confId=confId, work_dir=work_dir, tmp_dir=tmp_dir,
                           name=name, **kwargs)
        else:
            utils.radon_print('NWChem is not available.', level=3)

    else:
        return Psi4w(mol, confId=confId, work_dir=work_dir, tmp_dir=tmp_dir,
                     name=name, **kwargs)
