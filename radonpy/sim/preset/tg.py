#  Copyright (c) 2026. RadonPy developers. All rights reserved.
#  Use of this source code is governed by a BSD-3-style
#  license that can be found in the LICENSE file.
#  Author: Hiroki Sugisawa @ Mitsubishi Chemical Corp.
# ******************************************************************************
# sim.preset.tg module
# ******************************************************************************

"""Prepare cooling simulations and estimate glass-transition temperatures."""
import os
import glob
import re
import datetime
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from rdkit import Geometry as Geom
from ...core import calc, const, utils
from .. import gromacs, lammps, preset
from ..md import MD
from ..md_wrapper import MD_solver

from matplotlib import pyplot as plt

__version__ = '0.1.6'


class EQMD(preset.Preset):
    """Configure equilibration and cooling stages for glass-transition analysis.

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
    no_traj : bool
        Suppress trajectory output when the preset supports that option.
        Default is ``True``.
    solver : str
        Lammps or gromacs. Default is ``'lammps'``.
    interaction_profile : {None, 'portable'}
        None (RadonPy defaults) or 'portable' (str, for development and
        validation) gromacs requires an explicit barostat ('Parrinello-Rahman'
        or 'C-rescale') passed to exec.
    **kwargs : dict
        Read here: ``pre_in_file`` (default ``'%stg_pre.in' % self.prefix``),
        ``pre_log_file`` (default ``'%stg_pre.log' % self.prefix``),
        ``pre_dat_file`` (default ``'%stg_pre.data' % self.prefix``),
        ``pre_pickle_file`` (default ``'%stg_pre.pickle' % self.prefix``),
        ``pre_json_file`` (default ``'%stg_pre.json' % self.prefix``),
        ``eq_in_file`` (default ``'%stg_eq.in' % self.prefix``),
        ``eq_log_file`` (default ``'%stg_eq.log' % self.prefix``),
        ``eq_dat_file`` (default ``'%stg_eq.data' % self.prefix``),
        ``eq_pickle_file`` (default ``'%stg_eq.pickle' % self.prefix``),
        ``eq_json_file`` (default ``'%stg_eq.json' % self.prefix``),
        ``eq_restart_file`` (default ``'%stg_eq.rst' % self.prefix``),
        ``csv_file`` (default ``'%stg.csv' % self.prefix``), ``in_file``
        (default ``'%stg.in' % self.prefix``), ``log_file`` (default
        ``'%stg.log' % self.prefix``), ``dat_file`` (default ``'%stg.data' %
        self.prefix``), ``pickle_file`` (default ``'%stg.pickle' %
        self.prefix``), ``json_file`` (default ``'%stg.json' % self.prefix``),
        ``dump_file`` (default ``None``), ``xtc_file`` (default ``None``),
        ``dump_file`` (default ``'%stg.dump' % self.prefix``), ``xtc_file``
        (default ``'%stg.xtc' % self.prefix``), ``restart_file`` (default
        ``'%stg.rst' % self.prefix``), ``rg_file`` (default ``'%stg.profile' %
        self.prefix``). Forwarded to ``super().__init__``.
    """
    def __init__(self, mol, prefix='', work_dir=None, save_dir=None, solver_path=None, no_traj=True,
                 solver='lammps', interaction_profile=None, **kwargs):
        """Initialize EQMD. See the class docstring for parameters."""
        super().__init__(mol, prefix=prefix, work_dir=work_dir, save_dir=save_dir, solver_path=solver_path, **kwargs)
        self.solver = solver.lower()
        self.interaction_profile = interaction_profile
        self.data = {}
        self.curdir = os.getcwd()
        self.work_dir_tg = os.path.join(self.work_dir, 'md_tg')
        if not os.path.exists(self.work_dir_tg):
            os.mkdir(self.work_dir_tg)
      
        self.pre_in_file     = kwargs.get('pre_in_file',    '%stg_pre.in' % self.prefix)
        self.pre_log_file    = kwargs.get('pre_log_file',   '%stg_pre.log' % self.prefix)
        self.pre_dat_file    = kwargs.get('pre_dat_file',   '%stg_pre.data' % self.prefix)
        self.pre_pickle_file = kwargs.get('pre_pickle_file','%stg_pre.pickle' % self.prefix)
        self.pre_json_file   = kwargs.get('pre_json_file',  '%stg_pre.json' % self.prefix)
        
        self.eq_in_file     = kwargs.get('eq_in_file',     '%stg_eq.in' % self.prefix)
        self.eq_log_file    = kwargs.get('eq_log_file',    '%stg_eq.log' % self.prefix)
        self.eq_dat_file    = kwargs.get('eq_dat_file',    '%stg_eq.data' % self.prefix)
        self.eq_pickle_file = kwargs.get('eq_pickle_file', '%stg_eq.pickle' % self.prefix)
        self.eq_json_file   = kwargs.get('eq_json_file',   '%stg_eq.json' % self.prefix)
        self.eq_restart_file= kwargs.get('eq_restart_file','%stg_eq.rst' % self.prefix)
        
        self.csv_file    = kwargs.get('csv_file',    '%stg.csv' % self.prefix)
        self.in_file     = kwargs.get('in_file',     '%stg.in' % self.prefix)
        self.log_file    = kwargs.get('log_file',    '%stg.log' % self.prefix)
        self.dat_file    = kwargs.get('dat_file',    '%stg.data' % self.prefix)
        self.pickle_file = kwargs.get('pickle_file', '%stg.pickle' % self.prefix)
        self.json_file   = kwargs.get('json_file',   '%stg.json' % self.prefix)
        if no_traj:
            self.dump_file   = kwargs.get('dump_file')
            self.xtc_file    = kwargs.get('xtc_file')
        else:
            self.dump_file   = kwargs.get('dump_file',   '%stg.dump' % self.prefix)
            self.xtc_file    = kwargs.get('xtc_file',    '%stg.xtc' % self.prefix)
        self.restart_file= kwargs.get('restart_file','%stg.rst' % self.prefix)    
        self.rg_file     = kwargs.get('rg_file',     '%stg.profile' % self.prefix)
        
    def density_checker(self, t_start, t_stop, press=1.0, time_step=1.0, step=1e5, p_dump=1000, **kwargs):
        """Set up a temperature-ramp density test.

        Parameters
        ----------
        t_start : float
            Starting temperature in kelvin.
        t_stop : float
            Ending temperature in kelvin.
        press : float
            Pressure in atmospheres. Default is ``1.0``.
        time_step : float
            Integration time step in femtoseconds. Default is ``1.0``.
        step : int
            Number of steps to configure. Default is ``100000.0``.
        p_dump : float
            Pressure damping time in femtoseconds for real units. Default is
            ``1000``.
        **kwargs : dict
            Read here: ``pre_dat_file`` (default ``self.pre_dat_file``),
            ``pre_log_file`` (default ``self.pre_log_file``). Forwarded to
            ``md.add_md``.

        Returns
        -------
        MD
            Configured workflow for the documented stage.

        Notes
        -----
        Time steps of the density test are provided by step.
        """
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
#        md.dump_freq = kwargs.get('dump_freq',   1e10)
        md.dump_file = None
        md.xtc_file = None
        md.thermo_freq = 100 if int(step/1000)<100 else int(step/1000) if int(step/1000)<1000 else 1000
        md.dat_file = kwargs.get('pre_dat_file',   self.pre_dat_file)
        md.log_file = kwargs.get('pre_log_file',   self.pre_log_file)
        md.add_md('npt', step, time_step=time_step, shake=True, t_start=t_start, t_stop=t_stop,
                   p_start=press, p_stop=press, p_dump=p_dump, **kwargs)
        md.write_data = kwargs.get('pre_dat_file', self.pre_dat_file)
        return md
    
    def equilibration(self, temp, press=1.0, time_step=1.0, step=5e5, p_dump=1000, **kwargs):
        """Configure pre-cooling NPT equilibration.

        Parameters
        ----------
        temp : float
            Temperature in kelvin.
        press : float
            Pressure in atmospheres. Default is ``1.0``.
        time_step : float
            Integration time step in femtoseconds. Default is ``1.0``.
        step : int
            Number of steps to configure. Default is ``500000.0``.
        p_dump : float
            Pressure damping time in femtoseconds for real units. Default is
            ``1000``.
        **kwargs : dict
            Read here: ``eq_log_file`` (default ``self.eq_log_file``),
            ``pre_dat_file`` (default ``self.pre_dat_file``),
            ``set_init_velocity`` (default ``False``), ``eq_dat_file`` (default
            ``self.eq_dat_file``). Forwarded to ``md.add_md``.

        Returns
        -------
        MD
            Configured workflow for the documented stage.

        Notes
        -----
        Temperature and pressure are held at the specified values.
        """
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
#        md.dump_freq = kwargs.get('dump_freq',   1e10)
        md.dump_file = None
        md.xtc_file = None
        md.thermo_freq = 100 if int(step/1000)<100 else int(step/1000) if int(step/1000)<1000 else 1000
        md.log_file = kwargs.get('eq_log_file',   self.eq_log_file)
        md.dat_file = kwargs.get('pre_dat_file',   self.pre_dat_file)
        if kwargs.get('set_init_velocity', False):
            md.set_init_velocity = temp
        md.add_md('npt', step, time_step=time_step, shake=True, t_start=temp, t_stop=temp,
                   p_start=press, p_stop=press, p_dump=p_dump, **kwargs)
        md.write_data = kwargs.get('eq_dat_file', self.eq_dat_file)

        return md

    def step_wise(self, max_temp, min_temp, press=1.0, time_step=1.0, p_dump=1000, cooling_rate=1e3, interval_temp=10, **kwargs):
        """Configure stepped cooling with holds and ramps.

        Parameters
        ----------
        max_temp : float
            Upper cooling temperature in kelvin.
        min_temp : float
            Lower cooling temperature in kelvin.
        press : float
            Pressure in atmospheres. Default is ``1.0``.
        time_step : float
            Integration time step in femtoseconds. Default is ``1.0``.
        p_dump : float
            Pressure damping time in femtoseconds for real units. Default is
            ``1000``.
        cooling_rate : float
            Nominal number of MD steps per temperature interval. Each stage uses
            ``int(cooling_rate / 2)`` steps. Default is ``1000.0``.
        interval_temp : float
            Temperature interval in kelvin. Default is ``10``.
        **kwargs : dict
            Read here: ``log_file`` (default ``self.log_file``),
            ``eq_dat_file`` (default ``self.eq_dat_file``), ``dat_file``
            (default ``self.dat_file``). Forwarded to ``md.add_md``.

        Returns
        -------
        MD
            Configured workflow for the documented stage.

        Notes
        -----
        For each temperature from ``np.arange(max_temp, min_temp, -interval_temp)``,
        hold at that temperature and then ramp down by ``interval_temp``. Append a
        final hold at ``min_temp``. Integer truncation can reduce the step count per
        interval below ``cooling_rate``.
        """
        step = int(cooling_rate/2)
        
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
        md.dump_file = self.dump_file
        md.xtc_file = self.xtc_file
        md.thermo_freq = 100 if int(step/1000)<100 else int(step/1000) if int(step/1000)<1000 else 1000
        md.dump_freq = md.thermo_freq
        md.log_file = kwargs.get('log_file',    self.log_file)
        md.dat_file = kwargs.get('eq_dat_file', self.eq_dat_file)
        
        temp_range = np.arange(max_temp, min_temp, -interval_temp)
        n_sample = np.ones(len(temp_range)) *  cooling_rate
        for temp, n_sample in zip(temp_range, n_sample):
            md.add_md('npt', step, time_step=time_step, shake=True, t_start=temp, t_stop=temp,
                   p_start=press, p_stop=press, p_dump=p_dump, **kwargs)
            md.add_md('npt', step, time_step=time_step, shake=True, t_start=temp, t_stop=temp-interval_temp,
                   p_start=press, p_stop=press, p_dump=p_dump, **kwargs)
        md.add_md('npt', step, time_step=time_step, shake=True, t_start=min_temp, t_stop=min_temp,
            p_start=press, p_stop=press, p_dump=p_dump, **kwargs)
        md.write_data = kwargs.get('dat_file', self.dat_file)
        
        return md
    
    def quench(self, max_temp, min_temp, press=1.0, time_step=1.0, p_dump=1000, cooling_rate=1e3, interval_temp=10, **kwargs):
        """Configure stepwise temperature changes with intervening holds.

        Parameters
        ----------
        max_temp : float
            Upper cooling temperature in kelvin.
        min_temp : float
            Lower cooling temperature in kelvin.
        press : float
            Pressure in atmospheres. Default is ``1.0``.
        time_step : float
            Integration time step in femtoseconds. Default is ``1.0``.
        p_dump : float
            Pressure damping time in femtoseconds for real units. Default is
            ``1000``.
        cooling_rate : float
            Nominal number of MD steps per temperature interval. Each stage uses
            ``int(cooling_rate / 2)`` steps. Default is ``1000.0``.
        interval_temp : float
            Temperature interval in kelvin. Default is ``10``.
        **kwargs : dict
            Read here: ``log_file`` (default ``self.log_file``),
            ``eq_dat_file`` (default ``self.eq_dat_file``), ``dat_file``
            (default ``self.dat_file``). Forwarded to ``md.add_md``.

        Returns
        -------
        MD
            Configured workflow for the documented stage.

        Notes
        -----
        For each temperature from ``np.arange(max_temp, min_temp, -interval_temp)``,
        hold at that temperature, change the target by ``-interval_temp``, and
        hold at the new temperature. Each stage has a fixed temperature target.
        Append a final hold at ``min_temp``. Integer truncation can reduce the
        step count per interval below ``cooling_rate``.
        """
        step = int(cooling_rate/2)
        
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
        md.dump_file = self.dump_file
        md.xtc_file = self.xtc_file
        md.thermo_freq = 100 if int(step/1000)<100 else int(step/1000) if int(step/1000)<1000 else 1000
        md.log_file = kwargs.get('log_file',    self.log_file)
        md.dat_file = kwargs.get('eq_dat_file', self.eq_dat_file)
        
        temp_range = np.arange(max_temp, min_temp, -interval_temp)
        n_sample = np.ones(len(temp_range)) *  cooling_rate
        for temp, n_sample in zip(temp_range, n_sample):
            md.add_md('npt', step, time_step=time_step, shake=True, t_start=temp, t_stop=temp,
                   p_start=press, p_stop=press, p_dump=p_dump, **kwargs)
            md.add_md('npt', step, time_step=time_step, shake=True, t_start=temp-interval_temp, t_stop=temp-interval_temp,
                   p_start=press, p_stop=press, p_dump=p_dump, **kwargs)
        md.add_md('npt', step, time_step=time_step, shake=True, t_start=min_temp, t_stop=min_temp,
            p_start=press, p_stop=press, p_dump=p_dump, **kwargs)
        md.write_data = kwargs.get('dat_file', self.dat_file)
        
        return md
    
    def continuous(self, max_temp, min_temp, press=1.0, time_step=1.0, p_dump=1000, cooling_rate=1e3, interval_temp=10, **kwargs):
        
        """Configure one continuous temperature ramp.

        Parameters
        ----------
        max_temp : float
            Upper cooling temperature in kelvin.
        min_temp : float
            Lower cooling temperature in kelvin.
        press : float
            Pressure in atmospheres. Default is ``1.0``.
        time_step : float
            Integration time step in femtoseconds. Default is ``1.0``.
        p_dump : float
            Pressure damping time in femtoseconds for real units. Default is
            ``1000``.
        cooling_rate : float
            Nominal number of MD steps per temperature interval. Default is
            ``1000.0``.
        interval_temp : float
            Temperature interval in kelvin. Default is ``10``.
        **kwargs : dict
            Read here: ``log_file`` (default ``self.log_file``),
            ``eq_dat_file`` (default ``self.eq_dat_file``), ``dat_file``
            (default ``self.dat_file``). Forwarded to ``md.add_md``.

        Returns
        -------
        MD
            Configured workflow for the documented stage.

        Notes
        -----
        The single ramp uses ``int(cooling_rate * (max_temp - min_temp) /
        interval_temp)`` integration steps, with no terminal hold.
        """
        step = int( cooling_rate*(max_temp - min_temp)/interval_temp )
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
        md.dump_file = self.dump_file
        md.xtc_file = self.xtc_file
        md.thermo_freq = 100 if int(step/1000)<100 else int(step/1000) if int(step/1000)<1000 else 1000
        md.log_file = kwargs.get('log_file',    self.log_file)
        md.dat_file = kwargs.get('eq_dat_file', self.eq_dat_file)
        md.add_md('npt', step, time_step=time_step, shake=True, t_start=max_temp, t_stop=min_temp,
            p_start=press, p_stop=press, p_dump=p_dump, **kwargs)
        md.write_data = kwargs.get('dat_file', self.dat_file)
        return md


    def get_solver(self):
        """Return the configured glass-transition backend.

        Returns
        -------
        lammps.LAMMPS or gromacs.Gromacs
            Runner using the Tg working directory.
        """
        return MD_solver(md_solver=self.solver, work_dir=self.work_dir_tg, solver_path=self.solver_path)


    def analyzer(self):
        """Select the analyzer class for the configured solver.

        Returns
        -------
        type
            TGMD_analyze for LAMMPS or TGMD_analyze_gromacs for the GROMACS
            path.
        """
        return TGMD_analyze if self.solver == 'lammps' else TGMD_analyze_gromacs


    def analyze(self, ignore_log=[], **kwargs):

        """Construct an analyzer for the selected Tg backend.

        Parameters
        ----------
        ignore_log : sequence of str
            Log message prefixes or entries to exclude while reading output.
            Default is ``[]``.
        **kwargs : dict
            Read here: ``log_file`` (default ``self.log_file``). Forwarded to
            ``self.analyzer()``.

        Returns
        -------
        TGMD_analyze or TGMD_analyze_gromacs
            Analyzer initialized from the preset log.
        """
        analy = self.analyzer()(
            log_file  = os.path.join(self.work_dir_tg, kwargs.get('log_file', self.log_file)),
            ignore_log = ignore_log,
            **kwargs
        )

        return analy


class TGMD_analysis:
    """Analyze density tests and stepwise cooling logs.

    Parameters
    ----------
    log_file : str or path-like or None
        Path to the thermodynamic log. Default is ``None``.
    save_dir : str or None
        Directory for saved results. Default is ``None``.
    ignore_log : sequence of str
        Log message prefixes or entries to exclude while reading output.
        Default is ``[]``.
    **kwargs : dict
        Forwarded to ``super().__init__``.
    """
    def __init__(self, log_file=None, save_dir=None, ignore_log=[], **kwargs):
        """Initialize TGMD_analysis. See the class docstring for parameters."""
        super().__init__(log_file=log_file, ignore_log=ignore_log, **kwargs)
        self.save_dir = save_dir
    
    def density_checker(self, index):
        """Fit density as a function of temperature and suggest the next range.

        Parameters
        ----------
        index : int
            Index of the preliminary density-search pass.

        Returns
        -------
        dict
            Contains tg_next_temp, tg_init_density, and tg_init_density_check
            for the preliminary density search.
        """
        def function_fit(x, a, b):
            if index == 0:
                return -np.abs(a)*np.power(np.abs(x), 3) + b
            else:
                return -np.abs(a)*np.abs(x) + b
    
        def function_fit_rev(y, a, b):
            if index == 0:
                return np.power( -(y-b)/np.abs(a), 1/3)
            else:
                return -(y-b)/np.abs(a)
        
        df = self.read_log(self.log_file)[-1]
        df_x = df['Temp'].to_numpy()
        df_y = df['Density'].to_numpy()
        param, cov = curve_fit(function_fit, df_x, df_y)
        
        data = {}
        data['tg_next_temp'] = int(function_fit_rev(0.45, param[0], param[1])/50+0.5)*50
        data['tg_init_density'] = function_fit(np.max(df_x), param[0], param[1])
        if data['tg_init_density'] < 0.5:
            data['tg_init_density_check'] = True
        elif data['tg_next_temp'] <= df_x[-1]:
            data['tg_init_density_check'] = True
        else:
            data['tg_init_density_check'] = False
        
        return data
    
    def step_wise(self, ):
        #prop_list = ['Temp', 'E_vdwl', 'Volume', 'Density']
        """Fit two density regimes and estimate their intersection.

        Returns
        -------
        dict or None
            Tg in K, fit root-mean-square error, and slopes and intercepts for
            the two temperature regimes, or None if the implemented fit
            criteria reject the data.

        Notes
        -----
        Uses the cooling window identified from the staged thermo log.
        """
        prop_list = ['Temp', 'Density']
        def arg_get(index):
            return [True if p == index else False for p in prop_list]
        
        def linregression(X, Y):
            X = np.array([ [x, 1] for x in X[0]])
            return np.linalg.lstsq(X, Y[0], rcond=None)[0]
        
        df = self.read_log(self.log_file)
        df_mean = pd.DataFrame( [d[prop_list].mean() for d in df[0::2]] ).to_numpy().T
        df_index = df_mean[arg_get('Density')] <= 0.45
        # The fit starts at the coolest melt below 0.45 g/cm3, or at the hottest temperature when the melt stays denser.
        df_arg   = np.argsort(df_mean[arg_get('Temp'),df_index[0]])[0] if df_index[0].any() else 0
        df_mean = df_mean[:,df_arg:]
        ndim, ndata = df_mean.shape
        
        temp_max = np.max( df_mean[arg_get('Temp')][0] )
        temp_min = np.min( df_mean[arg_get('Temp')][0] )

        nskip_min = 5   # skip 50 K
        nskip_max = 10  # skip 100 K
        flag   = 0.02
        spacer = 0
        nignor = 0
        while nignor<10:
        #while spacer<ndata/4:
            rmse   = []
            tgs    = []
            slopes = []
            diff   = np.zeros( ndata )
            for i in range(nskip_max+spacer+nignor,ndata-nskip_min-nignor):
                temp_1 = df_mean[arg_get('Temp'),   spacer:i-nignor]
                dens_1 = df_mean[arg_get('Density'),spacer:i-nignor]
                a1, b1 = linregression( temp_1, dens_1)
                diff[spacer:i-nignor] = (a1*temp_1+b1) - (dens_1[0])
            
                temp_2 = df_mean[arg_get('Temp'),   i+nignor:]
                dens_2 = df_mean[arg_get('Density'),i+nignor:]
                a2, b2 = linregression( temp_2, dens_2 )
                diff[i+nignor:] = ((a2*temp_2+b2) - (dens_2[0]))
            
                slopes.append( [a1, b1, a2, b2] )
                rmse.append( np.sum( np.square( diff ) ) )
                tgs.append(  (b2-b1)/(a1-a2) )
            if rmse == []:
                return None
            elif ndata < 20:
                return None
            else:
                rmse_arg = np.argmin(np.array( rmse ))
                tg = tgs[rmse_arg]
                if rmse[rmse_arg] > flag:
                    #spacer += 5
                    nignor += 1
                else:
                    break
        
        if tg>temp_max or tg > 100: 
            plt.xlabel("Temperature [K]")
            plt.ylabel("Density [g/cm3]")
            plt.xlim( temp_min, temp_max )
            x1 = np.linspace(temp_max, tg-50, 20)
            y1 = slopes[rmse_arg][0]*x1 + slopes[rmse_arg][1]
            plt.plot(x1, y1, color='gray')
            x2 = np.linspace(temp_min, tg+50, 20)
            y2 = slopes[rmse_arg][2]*x2 + slopes[rmse_arg][3]
            plt.plot(x2, y2, color='gray')
            plt.scatter(df_mean[0], df_mean[1], color='black')
            plt.axvline(x=tg, ymin=0, ymax=2.0, linestyle="dashed", color='red', label='tg=%f'%(tg))
            plt.legend(loc='upper right')
            plt.savefig(os.path.join(self.save_dir, 'tg.png'))
            
            data = {}
            data['tg']      = tg
            data['tg_rmse'] = rmse[rmse_arg]
            data['tg_thermal_expansion_coef(upper_tg)'] = slopes[rmse_arg][0]
            data['tg_thermal_expansion_intercept(upper_tg)'] = slopes[rmse_arg][1]
            data['tg_thermal_expansion_coef(below_tg)'] = slopes[rmse_arg][2]
            data['tg_thermal_expansion_intercept(below_tg)'] = slopes[rmse_arg][3]
            return data
        else:
            return None
        
    def quench():
        """Reserve analysis for the quench cooling mode."""
        print('hello')
    def continuous():
        """Reserve analysis for the continuous cooling mode."""
        print('hello')


class TGMD_analyze(TGMD_analysis, lammps.Analyze):
    """Run glass-transition analysis on LAMMPS thermo logs.

    See ``TGMD_analysis``, ``lammps.Analyze`` for inherited methods and
    constructor parameters.
    """


class TGMD_analyze_gromacs(TGMD_analysis, gromacs.Analyze):
    """Run glass-transition analysis on GROMACS thermo logs.

    See ``TGMD_analysis``, ``gromacs.Analyze`` for inherited methods and
    constructor parameters.
    """

        
class TGMD(EQMD):
    """Estimate glass transition from the temperature dependence of density during
    cooling.

    See ``EQMD`` for inherited methods and constructor parameters.
    """
    def exec(self, temp, confId=0, min_temp=50.0, time_step=1.0, interval_temp=10,
             cooling_rate=1e3, eq_step=0.5, omp=1, mpi=1, gpu=0, intel='auto', opt='auto', **kwargs):
        """Run density tests, equilibration, and stepwise cooling to estimate Tg.

        Parameters
        ----------
        temp : float
            Starting temperature for the preliminary density search, in kelvin.
        confId : int
            RDKit conformer ID. Default is ``0``.
        min_temp : float
            Minimum cooling temperature in kelvin. Default is ``50.0``.
        time_step : float
            Reserved for compatibility. The density search, equilibration, and
            cooling builders use their own time step of 1 fs. Default is ``1.0``.
        interval_temp : float
            Temperature interval in kelvin. Default is ``10``.
        cooling_rate : float
            Nominal number of MD steps per cooling interval. Stored as
            ``data['tg_cooling_rate']`` and passed to ``step_wise``. Default is
            ``1000.0``.
        eq_step : float
            Reserved for compatibility. The equilibration stage uses 500,000
            integration steps. Default is ``0.5``.
        omp : int
            Number of OpenMP threads requested. Default is ``1``.
        mpi : int
            Number of MPI processes requested. Default is ``1``.
        gpu : int
            GPU count requested from the backend. Default is ``0``.
        intel : str or None
            LAMMPS Intel accelerator selection. Default is ``'auto'``.
        opt : str
            LAMMPS OPT accelerator selection, when used as an accelerator
            argument. Default is ``'auto'``.
        **kwargs : dict
            Options shared by ``density_checker``, ``equilibration``, and
            ``step_wise``. These include ``press`` (atm), ``p_dump`` (fs),
            and backend-supported ``thermostat`` and ``barostat`` settings.
            GROMACS NPT requires an explicit supported ``barostat``. File paths
            used later by the runner and analyzers are configured on the preset.

        Returns
        -------
        mol : rdkit.Chem.Mol
            Final cooled molecule, also stored as ``self.mol``.
        data : dict
            Cooling settings and Tg analysis results.

        Notes
        -----
        The run requires an MD-ready molecule with the selected conformer ID,
        cell, and backend-compatible force-field parameters. It writes stage
        inputs and outputs and saves density-search and equilibrated molecular
        states. LAMMPS writes density-search data to a ``.next`` file and replaces
        the prior data file after a successful run. A failed stepwise fit raises
        a RadonPy error.

        The reported duration uses the temperature span divided by
        ``interval_temp``, multiplied by ``cooling_rate``, with 1 fs per step.
        The actual schedule uses two stages of ``int(cooling_rate / 2)`` steps
        for each temperature in ``np.arange(max_temp, min_temp, -interval_temp)``,
        plus a final hold of the same length. An uneven temperature grid,
        integer truncation, or the final hold can make the two counts differ.
        ``cooling_rate`` specifies a nominal step count per interval. Calculating
        a physical cooling rate also requires the time step and a convention for
        including the holds.
        """
        lmp = self.get_solver()
    
        #
        # Density check algorithms
        #
        pre_cooling_rate = 2e2
        t_start, t_stop=temp, 800
        step = (t_stop-t_start)*pre_cooling_rate
        lmp.make_dat(self.mol, file_name=self.pre_dat_file, confId=confId)
        for i in range(10):
            dt1 = datetime.datetime.now()
            utils.radon_print('Density Search algorithm (tg_pre): No%02d (%d K -> %d K)'%(i+1, t_start, t_stop), level=1)
            pre_in_file, pre_log_file = self.pre_in_file, self.pre_log_file
            if self.solver != 'lammps':
                # LAMMPS appends every search run to one log; GROMACS keeps each run's files.
                numbered = lambda f: '%s_%02d%s' % (os.path.splitext(f)[0], i+1, os.path.splitext(f)[1])
                pre_in_file, pre_log_file = numbered(self.pre_in_file), numbered(self.pre_log_file)

            md1 = self.density_checker(
                t_start=t_start,
                t_stop=t_stop,
                step=(t_stop-t_start)*pre_cooling_rate,
                **{**kwargs, 'pre_log_file': pre_log_file}
            )

            # Separate input and output files for LAMMPS
            if self.solver == 'lammps':
                pre_data = md1.write_data
                md1.write_data = f'{pre_data}.next'

            self.mol = lmp.run(
                md1,
                mol=self.mol,
                confId=confId,
                input_file=pre_in_file,
                omp=omp,
                mpi=mpi,
                gpu=gpu,
                intel=intel,
                opt=opt
            )

            # Replace the input only after successful execution
            if self.solver == 'lammps':
                os.replace(
                    os.path.join(
                        self.work_dir_tg, md1.write_data
                    ),
                    os.path.join(
                        self.work_dir_tg, pre_data
                    )
                )

            dt2 = datetime.datetime.now()
            result = self.analyzer()(log_file=os.path.join(self.work_dir_tg, pre_log_file), save_dir=self.save_dir).density_checker(i)
            utils.radon_print('Complete Density Search algorithm (tg_pre: %0.2f). Elapsed time = %s' %(result['tg_init_density'], str(dt2-dt1)), level=1)
            if result['tg_init_density_check']:
                result['tg_max_temp'] = t_stop
                break
            else:
                t_start = t_stop
                t_stop  = result['tg_next_temp']        
        utils.MolToJSON(self.mol, os.path.join(self.save_dir, self.pre_json_file))
        utils.pickle_dump(self.mol, os.path.join(self.save_dir, self.pre_pickle_file))
        self.data.update(result)
        pd.DataFrame(self.data, index=[0]).to_csv(os.path.join(self.save_dir, self.csv_file))
        
        ####################
        #self.mol = utils.pickle_load( os.path.join(self.save_dir, self.pre_pickle_file) )
        #self.data = pd.read_csv(os.path.join(self.save_dir, self.csv_file)).iloc[0].to_dict()
        ####################
        
        #
        # Equilibration algorithm for Tg
        #
        dt1 = datetime.datetime.now()
        utils.radon_print('Equilibration (tg_eq) by %s is running...' % lmp.get_name, level=1)
        md2 = self.equilibration(temp=float(self.data['tg_max_temp']), step=5e5, **kwargs)
        self.mol = lmp.run(md2, mol=self.mol, confId=confId, input_file=self.eq_in_file,omp=omp, mpi=mpi, gpu=gpu, intel=intel, opt=opt)
        dt2 = datetime.datetime.now()
        utils.radon_print('Complete Equilibration (tg_eq). Elapsed time = %s' % str(dt2-dt1), level=1)
        utils.MolToJSON(self.mol, os.path.join(self.save_dir, self.eq_json_file))
        utils.pickle_dump(self.mol, os.path.join(self.save_dir, self.eq_pickle_file))
        
        ####################
        #self.mol = utils.pickle_load( os.path.join(self.save_dir, self.eq_pickle_file) )
        #self.data = pd.read_csv(os.path.join(self.save_dir, self.csv_file)).iloc[0].to_dict()
        ####################
        
        
        #
        # Glass transition (Tg) algorithm
        #
        self.data['tg_min_temp'] = min_temp
        self.data['tg_cooling_rate'] = cooling_rate
        self.data['tg_interval_temp'] = interval_temp
        t_step = (self.data['tg_max_temp'] - self.data['tg_min_temp'])/self.data['tg_interval_temp']*cooling_rate
        dt1 = datetime.datetime.now()
        utils.radon_print('Glass transition algorithm (tg) by %s is running...' % lmp.get_name, level=1)
        utils.radon_print('Total Computational Time: %d steps (= %0.2f ns)'%(t_step, t_step/1e6), level=1)
        md3 = self.step_wise(max_temp=self.data['tg_max_temp'], 
                             min_temp=self.data['tg_min_temp'], 
                             cooling_rate=self.data['tg_cooling_rate'], 
                             interval_temp=self.data['tg_interval_temp'], **kwargs)
        self.mol = lmp.run(md3, mol=self.mol, confId=confId, input_file=self.in_file, omp=omp, mpi=mpi, gpu=gpu, intel=intel, opt=opt)
        dt2 = datetime.datetime.now()
        utils.radon_print('Complete glass transition algorithm (tg). Elapsed time = %s' % str(dt2-dt1), level=1)
        
        result = self.analyzer()(log_file=os.path.join(self.work_dir_tg, self.log_file), save_dir=self.save_dir).step_wise()

        if result is None:
            utils.radon_print('Tg could not be calculated in TGMD_analyze.', level=3)
        else:
            self.data.update(result)
        
        return self.mol, self.data

        
class TGMD_Additional():
    """Reserve a future interface for additional glass-transition workflows."""
    def equilibration():
        """Reserve an additional Tg workflow entry point.

        Notes
        -----
        This development placeholder only prints a diagnostic message.
        """
        print('hello')
    def step_wise():
        """Reserve an additional Tg workflow entry point.

        Notes
        -----
        This development placeholder only prints a diagnostic message.
        """
        print('hello')
    def quench():
        """Reserve an additional Tg workflow entry point.

        Notes
        -----
        This development placeholder only prints a diagnostic message.
        """
        print('hello')
    def continuous():
        """Reserve an additional Tg workflow entry point.

        Notes
        -----
        This development placeholder only prints a diagnostic message.
        """
        print('hello')

