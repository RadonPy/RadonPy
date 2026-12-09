#  Copyright (c) 2025. RadonPy developers. All rights reserved.
#  Use of this source code is governed by a BSD-3-style
#  license that can be found in the LICENSE file.

# ******************************************************************************
# preset.__init__ module
# ******************************************************************************

"""Provide shared configuration and path handling for simulation presets."""
import os
import numpy as np
from ...core import utils

class Preset():
    """Initialize shared state for a molecular dynamics preset.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Input molecule, deep-copied before force-field style defaults are
        installed.
    prefix : str
        Filename prefix. A nonempty value is stored with a trailing underscore.
        Default is ``''``.
    work_dir : str or None
        Working directory. None uses the current directory. Default is
        ``None``.
    save_dir : str or None
        Analysis output directory. None uses analyze under work_dir. The
        constructor creates the directory if absent. Default is ``None``.
    solver_path : str or None
        Backend executable path override. Default is ``None``.
    **kwargs : dict
        Read in_file, top_file, pdb_file, log_file, dump_file, xtc_file,
        last_str, and last_data. Also read pair_style (lj/charmm/coul/long),
        cutoff_in (8 Å), cutoff_out (12 Å), neighbor_dis (2 Å), kspace_style
        (pppm), and kspace_style_accuracy (1e-6).

    Notes
    -----
    Force-field style properties on the copied molecule override or supply the
    preset's bonded and pair styles.
    """
    def __init__(self, mol, prefix='', work_dir=None, save_dir=None, solver_path=None, **kwargs):
        """Initialize Preset. See the class docstring for parameters."""
        self.mol = utils.deepcopy_mol(mol)
        self.prefix = prefix if prefix == '' else prefix+'_'
        self.work_dir = work_dir if work_dir is not None else './'
        self.save_dir = save_dir if save_dir is not None else os.path.join(self.work_dir, 'analyze')
        if not os.path.isdir(self.save_dir):
            os.mkdir(self.save_dir)
        self.solver_path = solver_path
        self.in_file = kwargs.get('in_file', '%seq1.in' % prefix)
        self.top_file = kwargs.get('top_file', '%seq1.data' % prefix)
        self.pdb_file = kwargs.get('pdb_file', '%stopology.pdb' % prefix)
        self.log_file = kwargs.get('log_file', '%seq1.log' % prefix)
        self.dump_file = kwargs.get('dump_file', '%seq1.dump' % prefix)
        self.xtc_file = kwargs.get('xtc_file', '%seq1.xtc' % prefix)
        self.last_str = kwargs.get('last_str', '%seq2_last.dump' % prefix)
        self.last_data = kwargs.get('last_data', '%seq2_last.data' % prefix)
        self.pair_style = kwargs.get('pair_style', 'lj/charmm/coul/long')
        self.cutoff_in = kwargs.get('cutoff_in', 8.0)
        self.cutoff_out = kwargs.get('cutoff_out', 12.0)
        self.neighbor_dis = kwargs.get('neighbor_dis', 2.0)
        self.kspace_style = kwargs.get('kspace_style', 'pppm')
        self.kspace_style_accuracy = kwargs.get('kspace_style_accuracy', '1e-6')

        self.uwstr = np.array([])
        self.wstr = np.array([])
        self.cell = np.array([])
        self.vel = np.array([])
        self.force = np.array([])

        if self.mol.HasProp('pair_style'):
            if self.mol.GetProp('pair_style') == 'lj':
                self.pair_style = 'lj/charmm/coul/long'
                self.pair_style_nonpbc = 'lj/charmm/coul/charmm'
            else:
                self.pair_style = self.mol.GetProp('pair_style')
                self.pair_style_nonpbc = self.mol.GetProp('pair_style')
        if self.mol.HasProp('bond_style'):
            self.bond_style = self.mol.GetProp('bond_style')
        else:
            self.mol.SetProp('bond_style', 'harmonic')
            self.bond_style = 'harmonic'
        if self.mol.HasProp('angle_style'):
            self.angle_style = self.mol.GetProp('angle_style')
        else:
            self.mol.SetProp('angle_style', 'harmonic')
            self.angle_style = 'harmonic'
        if self.mol.HasProp('dihedral_style'):
            self.dihedral_style = self.mol.GetProp('dihedral_style')
        else:
            self.mol.SetProp('dihedral_style', 'fourier')
            self.dihedral_style = 'fourier'
        if self.mol.HasProp('improper_style'):
            self.improper_style = self.mol.GetProp('improper_style')
        else:
            self.mol.SetProp('improper_style', 'cvff')
            self.improper_style = 'cvff'

