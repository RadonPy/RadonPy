#  Copyright (c) 2026. RadonPy developers. All rights reserved.
#  Use of this source code is governed by a BSD-3-style
#  license that can be found in the LICENSE file.

# ******************************************************************************
# sim.preset.eq module
# ******************************************************************************

"""Prepare and analyze equilibration and sampling workflows."""
import os
import glob
import re
import datetime
import numpy as np
from ...core import calc, const, utils
from .. import gromacs, lammps, preset
from ..md import MD
from ..md_wrapper import MD_solver

__version__ = '1.0b2'


class Equilibration(preset.Preset):
    """Configure packing, annealing, pressure conditioning, and sampling stages.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    prefix : str
        Prefix for output filenames. Default is ``''``.
    work_dir : str or None
        Directory for working files. Default is ``None``.
    save_dir : str or None
        Directory for saved results. Default is ``None``.
    solver_path : str or None
        Backend executable path override. Default is ``None``.
    no_traj_ann : bool
        Enable no trajectory ann when true. Default is ``False``.
    solver : str
        Lammps or gromacs. Default is ``'lammps'``.
    interaction_profile : {None, 'portable'}
        None (RadonPy defaults) or 'portable' (str, for development and
        validation) gromacs requires an explicit barostat ('Parrinello-Rahman'
        or 'C-rescale') passed to exec.
    **kwargs : dict
        Read here: ``in_file1`` (default ``'%seq1.in' % self.prefix``),
        ``in_file2`` (default ``'%seq2.in' % self.prefix``), ``in_file``
        (default ``'%seq3.in' % self.prefix``), ``dat_file1`` (default
        ``'%seq1.data' % self.prefix``), ``dat_file2`` (default ``'%seq2.data'
        % self.prefix``), ``dat_file`` (default ``'%seq3.data' %
        self.prefix``), ``pdb_file`` (default ``'%seq1.pdb' % self.prefix``),
        ``log_file1`` (default ``'%seq1.log' % self.prefix``), ``log_file2``
        (default ``'%seq2.log' % self.prefix``), ``log_file`` (default
        ``'%seq3.log' % self.prefix``), ``dump_file1`` (default ``None``),
        ``dump_file2`` (default ``None``), ``dump_file1`` (default
        ``'%seq1.dump' % self.prefix``), ``dump_file2`` (default ``'%seq2.dump'
        % self.prefix``), ``dump_file`` (default ``'%seq3.dump' %
        self.prefix``), ``xtc_file1`` (default ``None``), ``xtc_file2``
        (default ``None``), ``xtc_file1`` (default ``'%seq1.xtc' %
        self.prefix``), ``xtc_file2`` (default ``'%seq2.xtc' % self.prefix``),
        ``xtc_file`` (default ``'%seq3.xtc' % self.prefix``), ``rg_file``
        (default ``'%srg3.profile' % self.prefix``), ``last_str1`` (default
        ``'%seq1_last.dump' % self.prefix``), ``last_str2`` (default
        ``'%seq2_last.dump' % self.prefix``), ``last_str`` (default
        ``'%seq3_last.dump' % self.prefix``), ``last_data`` (default
        ``'%seq3_last.data' % self.prefix``), ``pickle_file1`` (default
        ``'%seq1_last.pickle' % self.prefix``), ``pickle_file2`` (default
        ``'%seq2_last.pickle' % self.prefix``), ``pickle_file`` (default
        ``'%seq3_last.pickle' % self.prefix``), ``json_file1`` (default
        ``'%seq1_last.json' % self.prefix``), ``json_file2`` (default
        ``'%seq2_last.json' % self.prefix``), ``json_file`` (default
        ``'%seq3_last.json' % self.prefix``). Forwarded to
        ``super().__init__``.
    """
    def __init__(self, mol, prefix='', work_dir=None, save_dir=None, solver_path=None, no_traj_ann=False,
                 solver='lammps', interaction_profile=None, **kwargs):
        """Initialize Equilibration. See the class docstring for parameters."""
        super().__init__(mol, prefix=prefix, work_dir=work_dir, save_dir=save_dir, solver_path=solver_path, **kwargs)
        self.solver = solver.lower()
        self.interaction_profile = interaction_profile

        self.in_file1 = kwargs.get('in_file1', '%seq1.in' % self.prefix)
        self.in_file2 = kwargs.get('in_file2', '%seq2.in' % self.prefix)
        self.in_file = kwargs.get('in_file', '%seq3.in' % self.prefix)
        self.dat_file1 = kwargs.get('dat_file1', '%seq1.data' % self.prefix)
        self.dat_file2 = kwargs.get('dat_file2', '%seq2.data' % self.prefix)
        self.dat_file = kwargs.get('dat_file', '%seq3.data' % self.prefix)
        self.pdb_file = kwargs.get('pdb_file', '%seq1.pdb' % self.prefix)
        self.log_file1 = kwargs.get('log_file1', '%seq1.log' % self.prefix)
        self.log_file2 = kwargs.get('log_file2', '%seq2.log' % self.prefix)
        self.log_file = kwargs.get('log_file', '%seq3.log' % self.prefix)
        if no_traj_ann:
            self.dump_file1 = kwargs.get('dump_file1')
            self.dump_file2 = kwargs.get('dump_file2')
        else:
            self.dump_file1 = kwargs.get('dump_file1', '%seq1.dump' % self.prefix)
            self.dump_file2 = kwargs.get('dump_file2', '%seq2.dump' % self.prefix)
        self.dump_file = kwargs.get('dump_file', '%seq3.dump' % self.prefix)
        if no_traj_ann:
            self.xtc_file1 = kwargs.get('xtc_file1')
            self.xtc_file2 = kwargs.get('xtc_file2')            
        else:
            self.xtc_file1 = kwargs.get('xtc_file1', '%seq1.xtc' % self.prefix)
            self.xtc_file2 = kwargs.get('xtc_file2', '%seq2.xtc' % self.prefix)
        self.xtc_file = kwargs.get('xtc_file', '%seq3.xtc' % self.prefix)
        self.rg_file = kwargs.get('rg_file', '%srg3.profile' % self.prefix)
        self.last_str1 = kwargs.get('last_str1', '%seq1_last.dump' % self.prefix)
        self.last_str2 = kwargs.get('last_str2', '%seq2_last.dump' % self.prefix)
        self.last_str = kwargs.get('last_str', '%seq3_last.dump' % self.prefix)
        self.last_data1 = self.dat_file2
        self.last_data2 = self.dat_file
        self.last_data = kwargs.get('last_data', '%seq3_last.data' % self.prefix)
        self.pickle_file1 = kwargs.get('pickle_file1', '%seq1_last.pickle' % self.prefix)
        self.pickle_file2 = kwargs.get('pickle_file2', '%seq2_last.pickle' % self.prefix)
        self.pickle_file = kwargs.get('pickle_file', '%seq3_last.pickle' % self.prefix)
        self.json_file1 = kwargs.get('json_file1', '%seq1_last.json' % self.prefix)
        self.json_file2 = kwargs.get('json_file2', '%seq2_last.json' % self.prefix)
        self.json_file = kwargs.get('json_file', '%seq3_last.json' % self.prefix)


    def packing(self, f_density=0.8, max_temp=700, comm_cutoff=8.0, **kwargs):

        """Prepare rapid packing toward the requested density.

        Parameters
        ----------
        f_density : float
            Target mass density in g/cm³. Default is ``0.8``.
        max_temp : float
            High temperature for packing or cycling, in kelvin. Default is
            ``700``.
        comm_cutoff : float
            Communication cutoff in angstroms. Default is ``8.0``.
        **kwargs : dict
            Read here: ``log_file`` (default ``self.log_file1``), ``dat_file``
            (default ``self.dat_file1``), ``dump_file`` (default
            ``self.dump_file1``), ``xtc_file`` (default ``self.xtc_file1``),
            ``last_str`` (default ``self.last_str1``), ``last_data`` (default
            ``self.last_data1``). Forwarded to ``md.add_md``.

        Returns
        -------
        MD
            Configured workflow for the documented stage.
        """
        mass = calc.mol_mass(self.mol)
        f_length = np.cbrt( (mass / const.NA) / (f_density / const.cm2ang**3)) / 2

        # Initial relaxation and packing
        md = MD(mol=self.mol, interaction_profile=self.interaction_profile)
        md.pair_style = 'lj/cut'
        md.cutoff_in = 3.0
        md.cutoff_out = ''
        md.kspace_style = 'none'
        md.kspace_style_accuracy = ''
        md.bond_style = self.bond_style
        md.angle_style = self.angle_style
        md.dihedral_style = self.dihedral_style
        md.improper_style = self.improper_style
        md.log_file = kwargs.get('log_file', self.log_file1)
        md.dat_file = kwargs.get('dat_file', self.dat_file1)
        md.dump_file = kwargs.get('dump_file', self.dump_file1)
        md.xtc_file = kwargs.get('xtc_file', self.xtc_file1)
        md.rst = True
        md.outstr = kwargs.get('last_str', self.last_str1)
        md.write_data = kwargs.get('last_data', self.last_data1)
        md.add.append('comm_modify cutoff %f' % comm_cutoff)

        md.add_min(min_style='cg')
        md.add_md('nvt', 20000, time_step=0.1, shake=False, t_start=300.0, t_stop=300.0, **kwargs)
        md.add_md('nvt', 1000000, time_step=1.0, shake=True, t_start=300.0, t_stop=max_temp, **kwargs)
        md.add_md('nvt', 1000000, time_step=1.0, shake=True, t_start=max_temp, t_stop=max_temp, **kwargs)
        md.wf[-1].add_deform(dftype='final', deform_fin_lo=-f_length, deform_fin_hi=f_length, axis='xyz')

        return md


    def annealing(self, max_temp=700.0, temp=300.0, press=1.0, step=5000000, set_init_velocity=False, **kwargs):

        """Prepare NVT annealing and pressure-coupled equilibration stages.

        Parameters
        ----------
        max_temp : float
            High temperature for packing or cycling, in kelvin. Default is
            ``700.0``.
        temp : float
            Temperature in kelvin. Default is ``300.0``.
        press : float
            Pressure in atmospheres. Default is ``1.0``.
        step : int
            Number of steps to configure. Default is ``5000000``.
        set_init_velocity : bool
            Enable set init velocity when true. Default is ``False``.
        **kwargs : dict
            Read here: ``log_file`` (default ``self.log_file2``), ``dat_file``
            (default ``self.dat_file2``), ``dump_file`` (default
            ``self.dump_file2``), ``xtc_file`` (default ``self.xtc_file2``),
            ``last_str`` (default ``self.last_str2``), ``last_data`` (default
            ``self.last_data2``). Forwarded to ``md.add_md``.

        Returns
        -------
        MD
            Configured workflow for the documented stage.
        """
        p_dump = 1000
        md = MD(mol=self.mol, interaction_profile=self.interaction_profile)
        md.pair_style = self.pair_style
        md.cutoff_in = self.cutoff_in
        md.cutoff_out = self.cutoff_out
        md.kspace_style = self.kspace_style
        md.kspace_style_accuracy = self.kspace_style_accuracy
        md.bond_style = self.bond_style
        md.angle_style = self.angle_style
        md.dihedral_style = self.dihedral_style
        md.improper_style = self.improper_style
        md.neighbor = '%s bin' % self.neighbor_dis
        md.log_file = kwargs.get('log_file', self.log_file2)
        md.dat_file = kwargs.get('dat_file', self.dat_file2)
        md.dump_file = kwargs.get('dump_file', self.dump_file2)
        md.xtc_file = kwargs.get('xtc_file', self.xtc_file2)
        md.rst = True
        md.outstr = kwargs.get('last_str', self.last_str2)
        md.write_data = kwargs.get('last_data', self.last_data2)
        if set_init_velocity:
            md.set_init_velocity = max_temp
        #if polarizable:
        #    md.add_drude()

        md.add_md('nvt', 20000, time_step=0.2, shake=False, t_start=max_temp, t_stop=max_temp, **kwargs)
        md.add_md('nvt', 100000, time_step=1.0, shake=True, t_start=max_temp, t_stop=max_temp, **kwargs)
        md.add_md('npt', 20000, time_step=1.0, shake=True, t_start=max_temp, t_stop=max_temp, p_start=press, p_stop=press, p_dump=p_dump, **kwargs)

        a_temp = np.linspace(max_temp, temp, int(step/100000)+1)
        for i in range(len(a_temp)-1):
            md.add_md('npt', 100000, time_step=1.0, shake=True, t_start=a_temp[i], t_stop=a_temp[i+1],
                      p_start=press, p_stop=press, p_dump=p_dump, **kwargs)

        return md


    def eq21step(self, temp=300, max_temp=600, press=1.0, max_press=50000, time_step=1.0,
                 step_list=None, press_ratio=None, set_init_velocity=False, **kwargs):

        """Prepare the 21-step equilibration schedule.

        Parameters
        ----------
        temp : float
            Temperature in kelvin. Default is ``300``.
        max_temp : float
            High temperature for packing or cycling, in kelvin. Default is
            ``600``.
        press : float
            Pressure in atmospheres. Default is ``1.0``.
        max_press : float
            Maximum pressure used in the cycling schedule in atmospheres.
            Default is ``50000``.
        time_step : float
            Integration time step in femtoseconds. Default is ``1.0``.
        step_list : sequence of int or None
            Stage durations in integration steps. Default is ``None``.
        press_ratio : float or None
            Scale factor used for stage pressures. Default is ``None``.
        set_init_velocity : bool
            Enable set init velocity when true. Default is ``False``.
        **kwargs : dict
            Read here: ``log_file`` (default ``self.log_file2``), ``dat_file``
            (default ``self.dat_file2``), ``dump_file`` (default
            ``self.dump_file2``), ``xtc_file`` (default ``self.xtc_file2``),
            ``last_str`` (default ``self.last_str2``), ``last_data`` (default
            ``self.last_data2``). Forwarded to ``md.add_md``.

        Returns
        -------
        MD
            Configured workflow for the documented stage.
        """
        if step_list is None:
            step_list = [
                [50000, 50000,  50000],
                [50000, 100000, 50000],
                [50000, 100000, 50000],
                [50000, 100000, 5000],
                [5000,  10000,  5000],
                [5000,  10000,  5000],
                [5000,  10000,  800000]
            ]

        if press_ratio is None:
            press_ratio = [0.02, 0.60, 1.00, 0.50, 0.10, 0.01]

        p_dump = 1000
        md = MD(mol=self.mol, interaction_profile=self.interaction_profile)
        md.pair_style = self.pair_style
        md.cutoff_in = self.cutoff_in
        md.cutoff_out = self.cutoff_out
        md.kspace_style = self.kspace_style
        md.kspace_style_accuracy = self.kspace_style_accuracy
        md.bond_style = self.bond_style
        md.angle_style = self.angle_style
        md.dihedral_style = self.dihedral_style
        md.improper_style = self.improper_style
        md.neighbor = '%s bin' % self.neighbor_dis
        md.log_file = kwargs.get('log_file', self.log_file2)
        md.dat_file = kwargs.get('dat_file', self.dat_file2)
        md.dump_file = kwargs.get('dump_file', self.dump_file2)
        md.xtc_file = kwargs.get('xtc_file', self.xtc_file2)
        md.rst = True
        md.outstr = kwargs.get('last_str', self.last_str2)
        md.write_data = kwargs.get('last_data', self.last_data2)
        if set_init_velocity:
            md.set_init_velocity = max_temp
        #if polarizable:
        #    md.add_drude()

        # 21 step compression/decompression equilibration protocol
        press_list = np.append(np.array(press_ratio) * max_press, press)
        for s, p in zip(step_list, press_list):
            md.add_md('nvt', int(s[0]), time_step=time_step, shake=True, t_start=max_temp, t_stop=max_temp,
                      add=['neigh_modify delay 0 every 1 check yes'], **kwargs)
            md.add_md('nvt', int(s[1]), time_step=time_step, shake=True, t_start=temp, t_stop=temp, **kwargs)
            md.add_md('npt', int(s[2]), time_step=time_step, shake=True, t_start=temp, t_stop=temp,
                      p_start=p, p_stop=p, p_dump=p_dump, add=['neigh_modify delay 0 every 1 check no'], **kwargs)

        return md


    def sampling(self, temp=300.0, press=1.0, step=5000000, **kwargs):

        """Prepare a constant-temperature, constant-pressure sampling stage.

        Parameters
        ----------
        temp : float
            Temperature in kelvin. Default is ``300.0``.
        press : float
            Pressure in atmospheres. Default is ``1.0``.
        step : int
            Number of steps to configure. Default is ``5000000``.
        **kwargs : dict
            Read here: ``log_file`` (default ``self.log_file``), ``dat_file``
            (default ``self.dat_file``), ``dump_file`` (default
            ``self.dump_file``), ``xtc_file`` (default ``self.xtc_file``),
            ``last_str`` (default ``self.last_str``), ``last_data`` (default
            ``self.last_data``), ``set_init_velocity`` (default ``False``).
            Forwarded to ``md.add_md``.

        Returns
        -------
        MD
            Configured workflow for the documented stage.
        """
        p_dump = 1000
        md = MD(mol=self.mol, interaction_profile=self.interaction_profile)
        md.pair_style = self.pair_style
        md.cutoff_in = self.cutoff_in
        md.cutoff_out = self.cutoff_out
        md.kspace_style = self.kspace_style
        md.kspace_style_accuracy = self.kspace_style_accuracy
        md.bond_style = self.bond_style
        md.angle_style = self.angle_style
        md.dihedral_style = self.dihedral_style
        md.improper_style = self.improper_style
        md.neighbor = '%s bin' % self.neighbor_dis
        md.log_file = kwargs.get('log_file', self.log_file)
        md.dat_file = kwargs.get('dat_file', self.dat_file)
        md.dump_file = kwargs.get('dump_file', self.dump_file)
        md.xtc_file = kwargs.get('xtc_file', self.xtc_file)
        md.rst = True
        md.outstr = kwargs.get('last_str', self.last_str)
        md.write_data = kwargs.get('last_data', self.last_data)
        if kwargs.get('set_init_velocity', False):
            md.set_init_velocity = temp
        #if polarizable:
        #    md.add_drude()

        md.add_md('npt', step, time_step=1.0, shake=True, t_start=temp, t_stop=temp,
                   p_start=press, p_stop=press, p_dump=p_dump, **kwargs)
        md.wf[-1].add_rg(file=self.rg_file)
        md.wf[-1].add_msd()

        return md


    def get_solver(self):
        """Construct the selected equilibration backend.

        Returns
        -------
        lammps.LAMMPS or gromacs.Gromacs
            Runner configured with the preset's paths.
        """
        return MD_solver(md_solver=self.solver, work_dir=self.work_dir, solver_path=self.solver_path)


    def check_lammps_input(self):
        """Check LAMMPS input."""
        if self.solver != 'lammps':
            # Later stages start from the final state of the preceding stage.
            raise NotImplementedError('make_lammps_input is available only for LAMMPS; use exec')


    def analyze(self, ignore_log=[], **kwargs):

        """Construct an analyzer from the preset's saved output filenames.

        Parameters
        ----------
        ignore_log : sequence of str
            Log message prefixes or entries to exclude while reading output.
            Default is ``[]``.
        **kwargs : dict
            Forwarded to ``analyzer``.

        Returns
        -------
        Equilibration_analyze or Equilibration_analyze_gromacs
            Log analyzer selected by the solver setting.
        """
        analyzer = Equilibration_analyze if self.solver == 'lammps' else Equilibration_analyze_gromacs
        analy = analyzer(
            log_file  = os.path.join(self.work_dir, self.log_file),
            traj_file = os.path.join(self.work_dir, self.xtc_file),
            pdb_file  = os.path.join(self.work_dir, self.pdb_file),
            dat_file  = os.path.join(self.work_dir, self.dat_file),
            rg_file   = os.path.join(self.work_dir, self.rg_file),
            ignore_log = ignore_log,
            **kwargs
        )

        return analy


class Equilibration_analyze(lammps.Analyze):
    """Analyze LAMMPS equilibration output and associated trajectory files.

    Parameters
    ----------
    log_file : str or path-like or None
        Path to the thermodynamic log. Default is ``'eq3.log'``.
    ignore_log : sequence of str
        Log message prefixes or entries to exclude while reading output.
        Default is ``[]``.
    **kwargs : dict
        Read here: ``totene_sma_sd_crit`` (default ``0.0005``),
        ``kinene_sma_sd_crit`` (default ``0.0005``), ``ebond_sma_sd_crit``
        (default ``0.001``), ``eangle_sma_sd_crit`` (default ``0.001``),
        ``edihed_sma_sd_crit`` (default ``0.002``), ``evdw_sma_sd_crit``
        (default ``30.0``), ``ecoul_sma_sd_crit`` (default ``None``),
        ``elong_sma_sd_crit`` (default ``0.001``), ``dens_sma_sd_crit``
        (default ``0.001``), ``rg_sd_crit`` (default ``0.01``),
        ``diffc_sma_sd_crit`` (default ``None``), ``Cp_sma_sd_crit`` (default
        ``None``), ``compress_sma_sd_crit`` (default ``None``),
        ``volexp_sma_sd_crit`` (default ``None``). Forwarded to
        ``super().__init__``.
    """
    def __init__(self, log_file='eq3.log', ignore_log=[], **kwargs):
        """Initialize Equilibration_analyze. See the class docstring for
        parameters.
        """
        super().__init__(log_file=log_file, ignore_log=ignore_log, **kwargs)
        self.totene_sma_sd_crit = kwargs.get('totene_sma_sd_crit', 0.0005)
        self.kinene_sma_sd_crit = kwargs.get('kinene_sma_sd_crit', 0.0005)
        self.ebond_sma_sd_crit = kwargs.get('ebond_sma_sd_crit', 0.001)
        self.eangle_sma_sd_crit = kwargs.get('eangle_sma_sd_crit', 0.001)
        self.edihed_sma_sd_crit = kwargs.get('edihed_sma_sd_crit', 0.002)
        self.evdw_sma_sd_crit = kwargs.get('evdw_sma_sd_crit', 30.0)
        self.ecoul_sma_sd_crit = kwargs.get('ecoul_sma_sd_crit', None)
        self.elong_sma_sd_crit = kwargs.get('elong_sma_sd_crit', 0.001)
        self.dens_sma_sd_crit = kwargs.get('dens_sma_sd_crit', 0.001)
        self.rg_sd_crit = kwargs.get('rg_sd_crit', 0.01)
        self.diffc_sma_sd_crit = kwargs.get('diffc_sma_sd_crit', None)
        self.Cp_sma_sd_crit = kwargs.get('Cp_sma_sd_crit', None)
        self.compress_sma_sd_crit = kwargs.get('compress_sma_sd_crit', None)
        self.volexp_sma_sd_crit = kwargs.get('volexp_sma_sd_crit', None)




class Equilibration_analyze_gromacs(gromacs.Analyze):
    """Analyze GROMACS equilibration output through the shared analysis interface.

    Equilibration analysis of GROMACS results; same criteria as Equilibration_analyze.

    See ``gromacs.Analyze`` for inherited methods and constructor parameters.
    """


class Annealing(Equilibration):
    """Configure an equilibration workflow based on packing and thermal annealing.

    See ``Equilibration`` for inherited methods and constructor parameters.
    """
    def exec(self, confId=0, f_density=0.8,
             max_temp=700.0, temp=300.0, press=1.0, ann_step=5, eq_step=8,
             omp=1, mpi=1, gpu=0, intel='auto', opt='auto', **kwargs):
        """Run packing, thermal annealing, and production equilibration.

        Execution of equilibration by annealing

        Parameters
        ----------
        confId : int
            Target conformer ID. Default is ``0``.
        f_density : float
            Target mass density in g/cm³. Default is ``0.8``.
        max_temp : float
            Maximum temperature in annealing (float, K). Default is ``700.0``.
        temp : float
            Finel temperature in annealing (float, K). Default is ``300.0``.
        press : float
            Pressure in atmospheres. Default is ``1.0``.
        ann_step : float
            Annealing duration in millions of time steps. Default is ``5``.
        eq_step : float
            Equilibration length in millions of integration steps. Default is
            ``8``.
        omp : int
            Number of threads of OpenMP. Default is ``1``.
        mpi : int
            Number of MPI process. Default is ``1``.
        gpu : int
            Number of GPU. Default is ``0``.
        intel : str or None
            LAMMPS Intel accelerator selection. Default is ``'auto'``.
        opt : str
            LAMMPS OPT accelerator selection, when used as an accelerator
            argument. Default is ``'auto'``.
        **kwargs : dict
            Read here: ``comm_cutoff`` (default ``8.0``). Forwarded to
            ``self.packing``, ``self.annealing``, ``self.sampling``.

        Returns
        -------
        rdkit.Chem.Mol
            Resulting molecule after the workflow.

        Notes
        -----

        Uses the preset's stored molecule and updates ``self.mol`` with the
        result. The molecule must have the selected conformer, a cell and
        backend-compatible force-field parameters, including partial charges
        when electrostatics are enabled. Writes solver inputs, configured
        trajectory or restart outputs, and saved molecular state.
        """

        utils.MolToPDBFile(self.mol, os.path.join(self.work_dir, self.pdb_file))
        lmp = self.get_solver()
        lmp.make_dat(self.mol, file_name=self.dat_file1, confId=confId)

        dt1 = datetime.datetime.now()
        utils.radon_print('Packing simulation (eq1) by %s is running...' % lmp.get_name, level=1)
        md1 = self.packing(f_density=f_density, max_temp=max_temp, comm_cutoff=kwargs.get('comm_cutoff', 8.0), **kwargs)
        self.mol = lmp.run(md1, mol=self.mol, confId=confId, input_file=self.in_file1, last_str=self.last_str1, last_data=self.last_data1,
                           omp=omp, mpi=mpi, gpu=gpu, intel=intel, opt=opt)
        utils.MolToJSON(self.mol, os.path.join(self.save_dir, self.json_file1))
        utils.pickle_dump(self.mol, os.path.join(self.save_dir, self.pickle_file1))
        dt2 = datetime.datetime.now()
        utils.radon_print('Complete packing simulation (eq1). Elapsed time = %s' % str(dt2-dt1), level=1)

        dt1 = datetime.datetime.now()
        utils.radon_print('Annealing simulation (eq2) by %s is running...' % lmp.get_name, level=1)
        md2 = self.annealing(max_temp=max_temp, temp=temp, press=press, step=int(1000000*ann_step), set_init_velocity=True, **kwargs)
        self.mol = lmp.run(md2, mol=self.mol, confId=confId, input_file=self.in_file2, last_str=self.last_str2, last_data=self.last_data2,
                           omp=omp, mpi=mpi, gpu=gpu, intel=intel, opt=opt)
        utils.MolToJSON(self.mol, os.path.join(self.save_dir, self.json_file2))
        utils.pickle_dump(self.mol, os.path.join(self.save_dir, self.pickle_file2))
        dt2 = datetime.datetime.now()
        utils.radon_print('Complete annealing simulation (eq2). Elapsed time = %s' % str(dt2-dt1), level=1)

        dt1 = datetime.datetime.now()
        utils.radon_print('Sampling simulation (eq3) by %s is running...' % lmp.get_name, level=1)
        md3 = self.sampling(temp=temp, press=press, step=int(1000000*eq_step), **kwargs)
        self.mol = lmp.run(md3, mol=self.mol, confId=confId, input_file=self.in_file, last_str=self.last_str, last_data=self.last_data,
                           omp=omp, mpi=mpi, gpu=gpu, intel=intel, opt=opt)
        utils.MolToJSON(self.mol, os.path.join(self.save_dir, self.json_file))
        utils.pickle_dump(self.mol, os.path.join(self.save_dir, self.pickle_file))
        dt2 = datetime.datetime.now()
        utils.radon_print('Complete sampling simulation (eq3). Elapsed time = %s' % str(dt2-dt1), level=1)

        return self.mol


    def make_lammps_input(self, confId=0, f_density=0.8, max_temp=700.0, temp=300.0, press=1.0, ann_step=5, eq_step=8, **kwargs):

        """Prepare LAMMPS inputs for the preset workflow.

        Parameters
        ----------
        confId : int
            RDKit conformer ID. Default is ``0``.
        f_density : float
            Target mass density in g/cm³. Default is ``0.8``.
        max_temp : float
            Upper stage temperature in kelvin. Default is ``700.0``.
        temp : float
            Temperature in kelvin. Default is ``300.0``.
        press : float
            Pressure in atmospheres. Default is ``1.0``.
        ann_step : float
            Annealing duration in millions of time steps. Default is ``5``.
        eq_step : float
            Equilibration length in millions of integration steps. Default is
            ``8``.
        **kwargs : dict
            Read here: ``comm_cutoff`` (default ``8.0``). Forwarded to
            ``self.packing``, ``self.annealing``, ``self.sampling``.

        Returns
        -------
        bool
            True after writing the input files.

        Notes
        -----
        This method generates inputs without launching the workflow.
        """
        self.check_lammps_input()
        utils.MolToPDBFile(self.mol, os.path.join(self.work_dir, self.pdb_file))
        lmp = lammps.LAMMPS(work_dir=self.work_dir, solver_path=self.solver_path)
        lmp.make_dat(self.mol, file_name=self.dat_file1, confId=confId)

        md1 = self.packing(f_density=f_density, max_temp=max_temp, comm_cutoff=kwargs.get('comm_cutoff', 8.0), **kwargs)
        lmp.make_input(md1, file_name=self.in_file1)

        md2 = self.annealing(max_temp=max_temp, temp=temp, press=press, step=int(1000000*ann_step), set_init_velocity=True, **kwargs)
        lmp.make_input(md2, file_name=self.in_file2)

        md3 = self.sampling(temp=temp, press=press, step=int(1000000*eq_step), **kwargs)
        lmp.make_input(md3, file_name=self.in_file)

        return True




class EQ21step(Equilibration):
    """Configure multistage equilibration with temperature and pressure cycling.

    See ``Equilibration`` for inherited methods and constructor parameters.
    """
    def exec(self, confId=0, f_density=0.8,
             max_temp=600.0, temp=300.0, press=1.0, max_press=50000, step_list=None, press_ratio=None,
             time_step=1.0, eq_step=5, omp=1, mpi=1, gpu=0, intel='auto', opt='auto', **kwargs):
        """Run packing, pressure and temperature cycling, and sampling.

        Execution of Larsen's 21 step compression/decompression equilibration protocol

        Parameters
        ----------
        confId : int
            Target conformer ID. Default is ``0``.
        f_density : float
            Target mass density in g/cm³. Default is ``0.8``.
        max_temp : float
            Maximum temperature in the protocole (float, K). Default is
            ``600.0``.
        temp : float
            Finel temperature in the protocole (float, K). Default is
            ``300.0``.
        press : float
            Pressure in atmospheres. Default is ``1.0``.
        max_press : float
            Maximum pressure in the protocole. Default is ``50000``.
        step_list : sequence of int or None
            Stage durations in integration steps. Default is ``None``.
        press_ratio : float or None
            Scale factor used for stage pressures. Default is ``None``.
        time_step : float or None
            Integration step in femtoseconds for real units. Default is
            ``1.0``.
        eq_step : float
            Equilibration length in millions of integration steps. Default is
            ``5``.
        omp : int
            Number of threads of OpenMP. Default is ``1``.
        mpi : int
            Number of MPI process. Default is ``1``.
        gpu : int
            Number of GPU. Default is ``0``.
        intel : str or None
            LAMMPS Intel accelerator selection. Default is ``'auto'``.
        opt : str
            LAMMPS OPT accelerator selection, when used as an accelerator
            argument. Default is ``'auto'``.
        **kwargs : dict
            Read here: ``comm_cutoff`` (default ``8.0``). Forwarded to
            ``self.packing``, ``self.eq21step``, ``self.sampling``.

        Returns
        -------
        rdkit.Chem.Mol
            Resulting molecule after the workflow.

        Notes
        -----

        Uses the preset's stored molecule and updates ``self.mol`` with the
        result. The molecule must have the selected conformer, a cell and
        backend-compatible force-field parameters, including partial charges
        when electrostatics are enabled. Writes solver inputs, configured
        trajectory or restart outputs, and saved molecular state.
        """

        utils.MolToPDBFile(self.mol, os.path.join(self.work_dir, self.pdb_file))
        lmp = self.get_solver()
        lmp.make_dat(self.mol, file_name=self.dat_file1, confId=confId)

        dt1 = datetime.datetime.now()
        utils.radon_print('Packing simulation (eq1) by %s is running...' % lmp.get_name, level=1)
        md1 = self.packing(f_density=f_density, comm_cutoff=kwargs.get('comm_cutoff', 8.0), **kwargs)
        self.mol = lmp.run(md1, mol=self.mol, confId=confId, input_file=self.in_file1, last_str=self.last_str1, last_data=self.last_data1,
                           omp=omp, mpi=mpi, gpu=gpu, intel=intel, opt=opt)
        utils.MolToJSON(self.mol, os.path.join(self.save_dir, self.json_file1))
        utils.pickle_dump(self.mol, os.path.join(self.save_dir, self.pickle_file1))
        dt2 = datetime.datetime.now()
        utils.radon_print('Complete packing simulation (eq1). Elapsed time = %s' % str(dt2-dt1), level=1)

        dt1 = datetime.datetime.now()
        utils.radon_print('Larsen\'s 21 step compression/decompression equilibration (eq2) by %s is running...' % lmp.get_name, level=1)
        md2 = self.eq21step(max_temp=max_temp, temp=temp, press=press, max_press=max_press,
                            step_list=step_list, press_ratio=press_ratio, time_step=time_step, set_init_velocity=True, **kwargs)
        self.mol = lmp.run(md2, mol=self.mol, confId=confId, input_file=self.in_file2, last_str=self.last_str2, last_data=self.last_data2,
                           omp=omp, mpi=mpi, gpu=gpu, intel=intel, opt=opt)
        utils.MolToJSON(self.mol, os.path.join(self.save_dir, self.json_file2))
        utils.pickle_dump(self.mol, os.path.join(self.save_dir, self.pickle_file2))
        dt2 = datetime.datetime.now()
        utils.radon_print('Complete Larsen 21 step compression/decompression equilibration (eq2). Elapsed time = %s' % str(dt2-dt1), level=1)

        dt1 = datetime.datetime.now()
        utils.radon_print('Sampling simulation (eq3) by %s is running...' % lmp.get_name, level=1)
        md3 = self.sampling(temp=temp, press=press, step=int(1000000*eq_step), **kwargs)
        self.mol = lmp.run(md3, mol=self.mol, confId=confId, input_file=self.in_file, last_str=self.last_str, last_data=self.last_data,
                           omp=omp, mpi=mpi, gpu=gpu, intel=intel, opt=opt)
        utils.MolToJSON(self.mol, os.path.join(self.save_dir, self.json_file))
        utils.pickle_dump(self.mol, os.path.join(self.save_dir, self.pickle_file))
        dt2 = datetime.datetime.now()
        utils.radon_print('Complete sampling simulation (eq3). Elapsed time = %s' % str(dt2-dt1), level=1)

        return self.mol


    def make_lammps_input(self, confId=0, f_density=0.8, max_temp=600.0, temp=300.0, press=1.0, max_press=50000,
                          step_list=None, press_ratio=None, time_step=1.0, eq_step=5, **kwargs):

        """Prepare LAMMPS inputs for the preset workflow.

        Parameters
        ----------
        confId : int
            RDKit conformer ID. Default is ``0``.
        f_density : float
            Target mass density in g/cm³. Default is ``0.8``.
        max_temp : float
            Upper stage temperature in kelvin. Default is ``600.0``.
        temp : float
            Temperature in kelvin. Default is ``300.0``.
        press : float
            Pressure in atmospheres. Default is ``1.0``.
        max_press : float
            Upper conditioning pressure in atmospheres. Default is ``50000``.
        step_list : sequence of int or None
            Stage durations in integration steps. Default is ``None``.
        press_ratio : float or None
            Scale factor used for stage pressures. Default is ``None``.
        time_step : float or None
            Integration step in femtoseconds for real units. Default is
            ``1.0``.
        eq_step : float
            Equilibration length in millions of integration steps. Default is
            ``5``.
        **kwargs : dict
            Read here: ``comm_cutoff`` (default ``8.0``). Forwarded to
            ``self.packing``, ``self.eq21step``, ``self.sampling``.

        Returns
        -------
        bool
            True after writing the input files.

        Notes
        -----
        This method generates inputs without launching the workflow.
        """
        self.check_lammps_input()
        utils.MolToPDBFile(self.mol, os.path.join(self.work_dir, self.pdb_file))
        lmp = lammps.LAMMPS(work_dir=self.work_dir, solver_path=self.solver_path)
        lmp.make_dat(self.mol, file_name=self.dat_file1, confId=confId)

        md1 = self.packing(f_density=f_density, comm_cutoff=kwargs.get('comm_cutoff', 8.0), **kwargs)
        lmp.make_input(md1, file_name=self.in_file1)

        md2 = self.eq21step(max_temp=max_temp, temp=temp, press=press, max_press=max_press,
                            step_list=step_list, press_ratio=press_ratio, time_step=time_step, set_init_velocity=True, **kwargs)
        lmp.make_input(md2, file_name=self.in_file2)

        md3 = self.sampling(temp=temp, press=press, step=int(1000000*eq_step), **kwargs)
        lmp.make_input(md3, file_name=self.in_file)

        return True




class Additional(Equilibration):
    """Configure further sampling of a previously equilibrated system.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    prefix : str
        Prefix for output filenames. Default is ``''``.
    work_dir : str or None
        Directory for working files. Default is ``None``.
    save_dir : str or None
        Directory for saved results. Default is ``None``.
    solver_path : str or None
        Backend executable path override. Default is ``None``.
    idx : int or None
        Index used to select or name the corresponding simulation output.
        Default is ``0``.
    **kwargs : dict
        Read here: ``in_file`` (default ``'%seq%i.in' % (self.prefix,
        self.idx)``), ``dat_file`` (default ``'%seq%i.data' % (self.prefix,
        self.idx)``), ``pdb_file`` (default ``'%seq%i.pdb' % (self.prefix,
        self.idx)``), ``log_file`` (default ``'%seq%i.log' % (self.prefix,
        self.idx)``), ``dump_file`` (default ``'%seq%i.dump' % (self.prefix,
        self.idx)``), ``xtc_file`` (default ``'%seq%i.xtc' % (self.prefix,
        self.idx)``), ``rg_file`` (default ``'%srg%i.profile' % (self.prefix,
        self.idx)``), ``last_str`` (default ``'%seq%i_last.dump' %
        (self.prefix, self.idx)``), ``last_data`` (default ``'%seq%i_last.data'
        % (self.prefix, self.idx)``), ``pickle_file`` (default
        ``'%seq%i_last.pickle' % (self.prefix, self.idx)``), ``json_file``
        (default ``'%seq%i_last.json' % (self.prefix, self.idx)``). Forwarded
        to ``super().__init__``.
    """
    def __init__(self, mol, prefix='', work_dir=None, save_dir=None, solver_path=None, idx=0, **kwargs):
        """Initialize Additional. See the class docstring for parameters."""
        super().__init__(mol, prefix=prefix, work_dir=work_dir, solver_path=solver_path, **kwargs)

        self.idx = get_final_idx(self.work_dir) + 1 if idx == 0 else idx

        self.in_file = kwargs.get('in_file', '%seq%i.in' % (self.prefix, self.idx))
        self.dat_file = kwargs.get('dat_file', '%seq%i.data' % (self.prefix, self.idx))
        self.pdb_file = kwargs.get('pdb_file', '%seq%i.pdb' % (self.prefix, self.idx))
        self.log_file = kwargs.get('log_file', '%seq%i.log' % (self.prefix, self.idx))
        self.dump_file = kwargs.get('dump_file', '%seq%i.dump' % (self.prefix, self.idx))
        self.xtc_file = kwargs.get('xtc_file', '%seq%i.xtc' % (self.prefix, self.idx))
        self.rg_file = kwargs.get('rg_file', '%srg%i.profile' % (self.prefix, self.idx))
        self.last_str = kwargs.get('last_str', '%seq%i_last.dump' % (self.prefix, self.idx))
        self.last_data = kwargs.get('last_data', '%seq%i_last.data' % (self.prefix, self.idx))
        self.pickle_file = kwargs.get('pickle_file', '%seq%i_last.pickle' % (self.prefix, self.idx))
        self.json_file = kwargs.get('json_file', '%seq%i_last.json' % (self.prefix, self.idx))


    def exec(self, confId=0, temp=300.0, press=1.0, eq_step=5, omp=1, mpi=1, gpu=0, intel='auto', opt='auto', **kwargs):
        """Run an additional equilibration stage and update the preset molecule.

        Execution of additional equilibration

        Parameters
        ----------
        confId : int
            Target conformer ID. Default is ``0``.
        temp : float
            Temperature(float, K). Default is ``300.0``.
        press : float
            Pressure in atmospheres. Default is ``1.0``.
        eq_step : float
            Equilibration length in millions of integration steps. Default is
            ``5``.
        omp : int
            Number of threads of OpenMP. Default is ``1``.
        mpi : int
            Number of MPI process. Default is ``1``.
        gpu : int
            Number of GPU. Default is ``0``.
        intel : str or None
            LAMMPS Intel accelerator selection. Default is ``'auto'``.
        opt : str
            LAMMPS OPT accelerator selection, when used as an accelerator
            argument. Default is ``'auto'``.
        **kwargs : dict
            Forwarded to ``self.sampling``.

        Returns
        -------
        rdkit.Chem.Mol
            Resulting molecule after the workflow.

        Notes
        -----

        Uses the preset's stored molecule and updates ``self.mol`` with the
        result. The molecule must have the selected conformer, a cell and
        backend-compatible force-field parameters, including partial charges
        when electrostatics are enabled. Writes solver inputs, configured
        trajectory or restart outputs, and saved molecular state. The starting data file is written from the
        stored molecule.
        """

        utils.MolToPDBFile(self.mol, os.path.join(self.work_dir, self.pdb_file))
        lmp = self.get_solver()
        lmp.make_dat(self.mol, file_name=self.dat_file, confId=confId)

        dt1 = datetime.datetime.now()
        utils.radon_print('Additional equilibration (eq%i) by %s is running...' % (self.idx, lmp.get_name), level=1)
        md = self.sampling(temp=temp, press=press, step=int(1000000*eq_step), **kwargs)
        self.mol = lmp.run(md, mol=self.mol, confId=confId, input_file=self.in_file, last_str=self.last_str, last_data=self.last_data,
                           omp=omp, mpi=mpi, gpu=gpu, intel=intel, opt=opt)
        utils.MolToJSON(self.mol, os.path.join(self.save_dir, self.json_file))
        utils.pickle_dump(self.mol, os.path.join(self.save_dir, self.pickle_file))
        dt2 = datetime.datetime.now()
        utils.radon_print('Complete additional equilibration (eq%i). Elapsed time = %s' % (self.idx, str(dt2-dt1)), level=1)

        return self.mol


    def make_lammps_input(self, confId=0, temp=300.0, press=1.0, eq_step=5, omp=1, mpi=1, gpu=0, **kwargs):

        """Prepare LAMMPS inputs for the preset workflow.

        Parameters
        ----------
        confId : int
            RDKit conformer ID. Default is ``0``.
        temp : float
            Temperature in kelvin. Default is ``300.0``.
        press : float
            Pressure in atmospheres. Default is ``1.0``.
        eq_step : float
            Equilibration length in millions of integration steps. Default is
            ``5``.
        omp : int
            Number of OpenMP threads requested. Default is ``1``.
        mpi : int
            Number of MPI processes requested. Default is ``1``.
        gpu : int
            GPU count requested from the backend. Default is ``0``.
        **kwargs : dict
            Forwarded to ``self.sampling``.

        Returns
        -------
        bool
            True after writing the input files.

        Notes
        -----
        This method generates inputs without launching the workflow.
        """
        self.check_lammps_input()
        utils.MolToPDBFile(self.mol, os.path.join(self.work_dir, self.pdb_file))
        lmp = lammps.LAMMPS(work_dir=self.work_dir, solver_path=self.solver_path)
        lmp.make_dat(self.mol, file_name=self.dat_file, confId=confId)

        md = self.sampling(temp=temp, press=press, step=int(1000000*eq_step), **kwargs)
        lmp.make_input(md, file_name=self.in_file)

        return True



def get_final_idx(work_dir):

    """Return final index.

    Parameters
    ----------
    work_dir : str or None
        Directory for working files.

    Returns
    -------
    int
        Index selected from the available equilibration output filenames.
    """
    idx = 0

    last_list  = glob.glob(os.path.join(work_dir, '*eq[0-9]_last.data'))
    last_list2 = glob.glob(os.path.join(work_dir, '*eq[0-9][0-9]_last.data'))
    last_list3 = glob.glob(os.path.join(work_dir, '*eq[0-9][0-9][0-9]_last.data'))

    last_plist  = glob.glob(os.path.join(work_dir, '*eq[0-9]_last.pickle'))
    last_plist2 = glob.glob(os.path.join(work_dir, '*eq[0-9][0-9]_last.pickle'))
    last_plist3 = glob.glob(os.path.join(work_dir, '*eq[0-9][0-9][0-9]_last.pickle'))

    last_jlist  = glob.glob(os.path.join(work_dir, '*eq[0-9]_last.json'))
    last_jlist2 = glob.glob(os.path.join(work_dir, '*eq[0-9][0-9]_last.json'))
    last_jlist3 = glob.glob(os.path.join(work_dir, '*eq[0-9][0-9][0-9]_last.json'))


    if len(last_jlist) > 0:
        last_list = last_jlist
        if len(last_jlist2) > 0:
            last_list.extend(last_jlist2)
        if len(last_jlist3) > 0:
            last_list.extend(last_jlist3)

        for file in last_list:
            file = os.path.basename(file)

            m = re.search(r'eq[0-9]+_last\.json$', file)
            if m is not None:
                mi = re.search(r'[0-9]+', m.group())
                i = int(mi.group())
                if i > idx: idx = i

    elif len(last_plist) > 0:
        last_list = last_plist
        if len(last_plist2) > 0:
            last_list.extend(last_plist2)
        if len(last_plist3) > 0:
            last_list.extend(last_plist3)

        for file in last_list:
            file = os.path.basename(file)

            m = re.search(r'eq[0-9]+_last\.pickle$', file)
            if m is not None:
                mi = re.search(r'[0-9]+', m.group())
                i = int(mi.group())
                if i > idx: idx = i

    elif len(last_list) > 0:
        if len(last_list2) > 0:
            last_list.extend(last_list2)
        if len(last_list3) > 0:
            last_list.extend(last_list3)

        for file in last_list:
            file = os.path.basename(file)

            m = re.search(r'eq[0-9]+_last\.data$', file)
            if m is not None:
                mi = re.search(r'[0-9]+', m.group())
                i = int(mi.group())
                if i > idx: idx = i

    else:
        utils.radon_print('Cannot find any last lammps data files or pickle files of equilibration stages in %s' % (work_dir), level=2)

    return idx


def get_final_data(work_dir):
    """Return final data.

    Parameters
    ----------
    work_dir : str or None
        Directory for working files.

    Returns
    -------
    str or None
        Path of the selected equilibration data output.
    """
    if type(work_dir) is not list:
        work_dir = [work_dir]

    data_file = None
    for d in work_dir:
        idx = get_final_idx(d)
        data_files = glob.glob(os.path.join(d, '*eq%i_last.data' % idx))
        if len(data_files) > 0:
            data_file = data_files[0]
            break

    return data_file


def get_final_pickle(save_dir):
    """Return final pickle.

    Parameters
    ----------
    save_dir : str or None
        Directory for saved results.

    Returns
    -------
    str or None
        Path of the selected equilibration pickle output.
    """
    if type(save_dir) is not list:
        save_dir = [save_dir]

    pickle_file = None
    for d in save_dir:
        idx = get_final_idx(d)
        pickle_files = glob.glob(os.path.join(d, '*eq%i_last.pickle' % idx))
        if len(pickle_files) > 0:
            pickle_file = pickle_files[0]
            break

    return pickle_file


def get_final_json(save_dir):
    """Return final JSON.

    Parameters
    ----------
    save_dir : str or None
        Directory for saved results.

    Returns
    -------
    str or None
        Path of the selected equilibration JSON output.
    """
    if type(save_dir) is not list:
        save_dir = [save_dir]

    json_file = None
    for d in save_dir:
        idx = get_final_idx(d)
        json_files = glob.glob(os.path.join(d, '*eq%i_last.json' % idx))
        if len(json_files) > 0:
            json_file = json_files[0]
            break

    return json_file


def del_dump(del_dir):
    """Delete the dump files selected by the equilibration cleanup routine.

    Parameters
    ----------
    del_dir : str or None
        Path used for del dir.

    Returns
    -------
    bool
        True when the check succeeds and False otherwise.
    """
    del_files = []
    if os.path.isdir(del_dir):
        idx = get_final_idx(del_dir)
        if idx == 0:
            idx = get_final_idx(os.path.join(del_dir, 'analyze'))
            if idx == 0:
                return False
        last_dump = 'eq%i.dump' % idx
        last_xtc = 'eq%i.xtc' % idx
        dump_list = sorted(glob.glob(os.path.join(del_dir, '*.dump')))
        xtc_list = sorted(glob.glob(os.path.join(del_dir, '*.xtc')))
        traj_list = dump_list + xtc_list
        for traj in traj_list:
            bn = os.path.basename(traj)
            if '_last.dump' in bn or last_dump == bn or last_xtc == bn:
                continue
            else:
                os.remove(traj)
                utils.radon_print('%s is deleted' % traj, level=1)

    return True


def restore(save_dir, **kwargs):
    """Restore a saved equilibrated molecule.

    Parameters
    ----------
    save_dir : str or None
        Directory for saved results.
    **kwargs : dict
        Accepted by the signature and unused in this implementation.

    Returns
    -------
    rdkit.Chem.Mol or None
        Restored molecule when the configured saved structure exists.
    """
    pkl = get_final_pickle(save_dir)
    mol = utils.pickle_load(pkl)
    return mol


def helper_options():
    """Return the defaults recognized by the pipeline helper.

    Returns
    -------
    dict
        Options specific to the equilibration workflow.
    """
    op = {'check_eq': False}
    return op

