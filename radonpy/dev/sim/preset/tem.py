#  Copyright (c) 2026. RadonPy developers. All rights reserved.
#  Use of this source code is governed by a BSD-3-style
#  license that can be found in the LICENSE file.

# CAUTION!!
# This preset module is currently under development.
# Validity of calculation results has not been verified.

# ******************************************************************************
# sim.preset.dev.tem module
# ******************************************************************************

"""Prepare experimental uniaxial deformation runs and estimate elastic moduli."""
import os
import numpy as np
from scipy import stats
import pandas as pd
from matplotlib import pyplot as pp
from rdkit import Geometry as Geom
from ....sim import lammps, preset
from ....sim.md import MD
from ....core import utils, calc, const

__version__ = '1.0b2'

utils.radon_print('The preset module preset.tem is currently under development. Validity of calculation results has not been verified.', level=2)


class NEMD_tensile(preset.Preset):
    """Configure experimental uniaxial cell deformation stages.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    axis : {'x', 'y', 'z'}
        Cartesian direction associated with the operation. Default is ``'x'``.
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
    no_traj : bool
        Suppress trajectory output when the preset supports that option.
        Default is ``False``.
    **kwargs : dict
        Read here: ``dat_file`` (default ``'%snemd_tensile_%i.data' %
        (self.prefix, idx)``), ``pdb_file`` (default ``'%snemd_tensile_%i.pdb'
        % (self.prefix, idx)``), ``in_file`` (default
        ``'%snemd_tensile_%s_%i.in' % (self.prefix, ax, idx)``), ``log_file``
        (default ``'%snemd_tensile_%s_%i.log' % (self.prefix, ax, idx)``),
        ``dump_file`` (default ``None``), ``xtc_file`` (default ``None``),
        ``dump_file`` (default ``'%snemd_tensile_%s_%i.dump' % (self.prefix,
        ax, idx)``), ``xtc_file`` (default ``'%snemd_tensile_%s_%i.xtc' %
        (self.prefix, ax, idx)``), ``last_str``, ``last_data``, ``json_file``.
        Forwarded to ``super().__init__``.

    Notes
    -----
    This API is under development.
    """
    def __init__(self, mol, axis='x', prefix='', work_dir=None, save_dir=None, solver_path=None, idx=0, no_traj=False, **kwargs):
        """Initialize NEMD_tensile. See the class docstring for parameters."""
        super().__init__(mol, prefix=prefix, work_dir=work_dir, save_dir=save_dir, solver_path=solver_path, **kwargs)
        self.axis = axis
        self.dat_file = {}
        self.pdb_file = {}
        self.in_file = {}
        self.log_file = {}
        self.dump_file = {}
        self.xtc_file = {}
        self.last_str = {}
        self.last_data = {}
        self.json_file = {}

        self.dat_file = kwargs.get('dat_file', '%snemd_tensile_%i.data' % (self.prefix, idx))
        self.pdb_file = kwargs.get('pdb_file', '%snemd_tensile_%i.pdb' % (self.prefix, idx))

        for ax in ['x', 'y', 'z']:
            self.in_file[ax] = kwargs.get('in_file', '%snemd_tensile_%s_%i.in' % (self.prefix, ax, idx))
            self.log_file[ax] = kwargs.get('log_file', '%snemd_tensile_%s_%i.log' % (self.prefix, ax, idx))
            if no_traj:
                self.dump_file[ax] = kwargs.get('dump_file')
                self.xtc_file[ax] = kwargs.get('xtc_file')
            else:
                self.dump_file[ax] = kwargs.get('dump_file', '%snemd_tensile_%s_%i.dump' % (self.prefix, ax, idx))
                self.xtc_file[ax] = kwargs.get('xtc_file', '%snemd_tensile_%s_%i.xtc' % (self.prefix, ax, idx))
            self.last_str[ax] = kwargs.get('last_str', '%snemd_tensile_%s_%i_last.dump' % (self.prefix, ax, idx))
            self.last_data[ax] = kwargs.get('last_data', '%snemd_tensile_%s_%i_last.data' % (self.prefix, ax, idx))
            self.json_file[ax] = kwargs.get('json_file', '%snemd_tensile_%s_%i_last.json' % (self.prefix, ax, idx))


    def uniaxial(self, step=2000000, time_step=1.0, scale=1.10, axis='x', n_split=1,
                temp=300.0, f_temp=None, press=1.0, f_press=None, **kwargs):

        """Prepare uniaxial deformation stages with transverse pressure coupling.

        Parameters
        ----------
        step : int
            Number of MD steps for deformation. Default is ``2000000``.
        time_step : float
            Integration step in femtoseconds. Default is ``1.0``.
        scale : float
            Final length factor along the selected axis. Default is ``1.1``.
        axis : {'x', 'y', 'z'}
            Axis to deform. Default is ``'x'``.
        n_split : int
            Number of deformation stages. Default is ``1``.
        temp : float
            Temperature in kelvin. Default is ``300.0``.
        f_temp : float or None
            Final thermostat temperature in kelvin. None uses the starting
            temperature where a ramp is configured. Default is ``None``.
        press : float
            Starting pressure in atmospheres. Default is ``1.0``.
        f_press : float or None
            Final pressure in atmospheres. Default is ``None``.
        **kwargs : dict
            Forwarded to ``md.add_md``.

        Returns
        -------
        MD
            Configured stages in run order.
        """
        self.axis = axis
        md = MD()
        md.pair_style = self.pair_style
        md.cutoff_in = self.cutoff_in
        md.cutoff_out = self.cutoff_out
        md.kspace_style = 'pppm'
        md.kspace_style_accuracy = '1e-6'
        md.log_file = self.log_file[axis]
        md.dat_file = self.dat_file
        md.dump_file = self.dump_file[axis]
        md.xtc_file = self.xtc_file[axis]
        md.rst = True
        md.outstr = self.last_str[axis]
        md.write_data = self.last_data[axis]

        if f_temp is None: f_temp = temp
        if f_press is None: f_press = press
        md.add_md('npt', 10000, time_step=0.2, shake=False, t_start=temp, t_stop=f_temp, p_start=press, p_stop=f_press, **kwargs)

        if n_split > 1:
            s_scale = (scale - 1) / n_split
            r_scale = [(1.0+s_scale*(i+1)) for i in range(n_split)]
            c_scale = [(r_scale[i]/r_scale[i-1]) if i > 0 else r_scale[0] for i in range(n_split)]
            for s in c_scale:
                md.add_md('npt', step, time_step=time_step, shake=True, t_start=temp, t_stop=f_temp, p_start=press, p_stop=f_press, **kwargs)
                md.wf[-1].add_deform(dftype='scale', deform_scale=s, axis=axis)
                md.wf[-1].add_variable([
                    ['p',   'equal', 'press'],
                    ['pxx', 'equal', 'pxx'],
                    ['pyy', 'equal', 'pyy'],
                    ['pzz', 'equal', 'pzz'],
                    ['pxy', 'equal', 'pxy'],
                    ['pxz', 'equal', 'pxz'],
                    ['pyz', 'equal', 'pyz']
                ])
                md.wf[-1].add_timeave(name='pave', var=['v_p', 'v_pxx', 'v_pyy', 'v_pzz', 'v_pxy', 'v_pxz', 'v_pyz'], nounfix=True)

        else:
            md.add_md('npt', step, time_step=time_step, shake=True, t_start=temp, t_stop=f_temp, p_start=press, p_stop=f_press, **kwargs)
            md.wf[-1].add_deform(dftype='scale', deform_scale=scale, axis=axis)
            md.wf[-1].add_variable([
                ['p',   'equal', 'press'],
                ['pxx', 'equal', 'pxx'],
                ['pyy', 'equal', 'pyy'],
                ['pzz', 'equal', 'pzz'],
                ['pxy', 'equal', 'pxy'],
                ['pxz', 'equal', 'pxz'],
                ['pyz', 'equal', 'pyz']
            ])
            md.wf[-1].add_timeave(name='pave', var=['v_p', 'v_pxx', 'v_pyy', 'v_pzz', 'v_pxy', 'v_pxz', 'v_pyz'], nounfix=True)

        return md


    def analyze(self):

        """Construct the analyzer for the experimental deformation output.

        Returns
        -------
        lammps.Analyze
            Analyzer configured for the deformation files.
        """
        analy = lammps.Analyze(
            log_file  = os.path.join(self.work_dir, self.log_file['x']),
            pdb_file  = os.path.join(self.work_dir, self.pdb_file),
            dat_file  = os.path.join(self.work_dir, self.dat_file),

            work_dir = self.work_dir,
            save_dir = self.save_dir,
            log_file_list  = self.log_file,
            traj_file_list = self.xtc_file
        )

        return analy


class NEMD_tensile_modulus(NEMD_tensile):
    """Run experimental axial deformations to estimate elastic moduli.

    See ``NEMD_tensile`` for inherited methods and constructor parameters.

    Notes
    -----
    This API is under development.
    """
    def exec(self, confId=0, step=1000000, time_step=1.0, scale=0.90, temp=300.0, f_temp=None, press=1.0, f_press=None,
                omp=1, mpi=1, gpu=0, intel='auto', opt='auto', **kwargs):
        """Run the deformation workflow along each Cartesian axis.

        NEMD simulation of tensile modulus and poisson ratio by uniaxial stretching along each x, y, and z axis with NPT ensemble

        Parameters
        ----------
        confId : int
            Target conformer ID. Default is ``0``.
        step : int
            Number of MD steps. Default is ``1000000``.
        time_step : float
            Integration step in femtoseconds. Default is ``1.0``.
        scale : float
            Axial cell-length factor. Default is ``0.9``.
        temp : float
            Initial temperature (float, K). Default is ``300.0``.
        f_temp : float or None
            Final temperature (float or None, K). Default is ``None``.
        press : float
            Starting pressure in atmospheres. Default is ``1.0``.
        f_press : float or None
            Final pressure (float or None, atm). Default is ``None``.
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
            Forwarded to ``self.uniaxial``.

        Returns
        -------
        rdkit.Chem.Mol
            Molecule produced by the workflow.

        Notes
        -----
        The default scale 0.90 shortens the selected axis. Elastic moduli are
        derived separately from the resulting trajectories.
        """

        utils.MolToPDBFile(self.mol, os.path.join(self.work_dir, self.pdb_file))
        lmp = lammps.LAMMPS(work_dir=self.work_dir, solver_path=self.solver_path)
        lmp.make_dat(self.mol, file_name=self.dat_file, confId=confId)

        for axis in ['x', 'y', 'z']:
            mol = utils.deepcopy_mol(self.mol)
            md = self.uniaxial(step=step, time_step=time_step, scale=scale, axis=axis, n_split=1,
                            temp=temp, f_temp=f_temp, press=press, f_press=f_press, **kwargs)
            mol = lmp.run(md, mol=mol, confId=confId, input_file=self.in_file[axis], last_str=self.last_str[axis],
                            last_data=self.last_data[axis], omp=omp, mpi=mpi, gpu=gpu, intel=intel, opt=opt)
            utils.MolToJSON(mol, os.path.join(self.save_dir, self.json_file[axis]))

        return mol


    def make_lammps_input(self, confId=0, step=1000000, time_step=1.0, scale=0.90,
                temp=300.0, f_temp=None, press=1.0, f_press=None, **kwargs):

        """Write the LAMMPS input files for the requested deformation.

        Parameters
        ----------
        confId : int
            RDKit conformer ID. Default is ``0``.
        step : int
            Number of simulation or workflow steps. Default is ``1000000``.
        time_step : float or None
            Integration step in femtoseconds for real units. Default is
            ``1.0``.
        scale : float
            Axial cell-length factor. Default is ``0.9``.
        temp : float
            Temperature in kelvin. Default is ``300.0``.
        f_temp : float or None
            Final thermostat temperature in kelvin. None uses the starting
            temperature where a ramp is configured. Default is ``None``.
        press : float
            Starting pressure in atmospheres. Default is ``1.0``.
        f_press : float or None
            Final pressure in atmospheres. None uses the starting pressure
            where a ramp is configured. Default is ``None``.
        **kwargs : dict
            Forwarded to ``self.uniaxial``.

        Returns
        -------
        bool
            True after writing the inputs.
        """
        utils.MolToPDBFile(self.mol, os.path.join(self.work_dir, self.pdb_file))
        lmp = lammps.LAMMPS(work_dir=self.work_dir, solver_path=self.solver_path, check_lammps_package=False)
        lmp.make_dat(self.mol, file_name=self.dat_file, confId=confId)

        for axis in ['x', 'y', 'z']:
            md = self.uniaxial(step=step, time_step=time_step, scale=scale, axis=axis,
                            temp=temp, f_temp=f_temp, press=press, f_press=f_press, **kwargs)
            lmp.make_input(md, file_name=self.in_file[axis])

        return True


    def analyze(self, ignore_log=[], **kwargs):

        """Construct the directional elastic-property analyzer.

        Parameters
        ----------
        ignore_log : sequence of str
            Log message prefixes or entries to exclude while reading output.
            Default is ``[]``.
        **kwargs : dict
            Forwarded to ``NEMD_tensile_modulus_analyze``.

        Returns
        -------
        NEMD_tensile_modulus_analyze
            Analyzer configured for the saved directional logs.
        """
        analy = NEMD_tensile_modulus_analyze(
            log_file  = os.path.join(self.work_dir, self.log_file['x']),
            traj_file = os.path.join(self.work_dir, self.xtc_file['x']) if self.xtc_file['x'] is not None else None,
            pdb_file  = os.path.join(self.work_dir, self.pdb_file),
            dat_file  = os.path.join(self.work_dir, self.dat_file),

            work_dir = self.work_dir,
            save_dir = self.save_dir,
            log_file_list  = self.log_file,
            traj_file_list = self.xtc_file,
            ignore_log = ignore_log,
            **kwargs
        )

        return analy


class NEMD_tensile_modulus_analyze(lammps.Analyze):
    """Fit directional elastic properties from deformation thermo logs.

    Parameters
    ----------
    prefix : str
        Prefix for output filenames. Default is ``''``.
    target : int
        Index of the target thermo segment. Default is ``-1``.
    ignore_log : sequence of str
        Log message prefixes or entries to exclude while reading output.
        Default is ``[]``.
    **kwargs : dict
        Read here: ``work_dir`` (default ``'./'``), ``save_dir`` (default
        ``self.work_dir``), ``log_file_list``, ``traj_file_list``. Forwarded to
        ``super().__init__``.

    Notes
    -----
    This API is under development.
    """
    def __init__(self, prefix='', target=-1, ignore_log=[], **kwargs):
        """Initialize NEMD_tensile_modulus_analyze. See the class docstring for
        parameters.
        """
        super().__init__(ignore_log=ignore_log, **kwargs)
        self.work_dir = kwargs.get('work_dir', './')
        self.save_dir = kwargs.get('save_dir', self.work_dir)

        self.log_file_list = kwargs.get('log_file_list',
            {
                'x': 'nemd_tensile_x_0.log',
                'y': 'nemd_tensile_y_0.log',
                'z': 'nemd_tensile_z_0.log'
            })

        self.traj_file_list = kwargs.get('traj_file_list',
            {
                'x': 'nemd_tensile_x_0.xtc',
                'y': 'nemd_tensile_y_0.xtc',
                'z': 'nemd_tensile_z_0.xtc'
            })

        self.df_axis = {
            'x': self.read_log(os.path.join(self.work_dir, self.log_file_list['x'])),
            'y': self.read_log(os.path.join(self.work_dir, self.log_file_list['y'])),
            'z': self.read_log(os.path.join(self.work_dir, self.log_file_list['z']))
        }

        self.tensile_mod_data = {}
        self.poisson_ratio_data = {}
        self.bulk_mod_data = {}
        self.shear_mod_data = {}
        self.lame_const_data = {}
        self.speed_sound_data = {}
        self.speed_sound_s_data = {}


    def calc_tensile_prop(self, n_split=1):
        """Estimate directional Young's moduli and Poisson ratios.

        Parameters
        ----------
        n_split : int
            Number of final thermo segments to concatenate for each direction.
            Default is ``1``.

        Returns
        -------
        dict
            Mean and directional values under tem_tensile_modulus and
            tem_poisson_ratio, with tem_bulk_modulus, tem_shear_modulus, and
            tem_lame_constant analogues. Directional entries have _x, _y, and
            _z suffixes.

        Notes
        -----
        Converts pressure in atmospheres to stress in MPa with a minus sign and
        transforms engineering strain with log(1 + strain). The bulk, shear,
        and first Lamé estimates use isotropic elastic formulas.
        """
        young_m = {}
        poisson = {}

        for i, axis in enumerate(['x', 'y', 'z']):
            strain = {}
            true_strain = {}
            df = pd.concat([self.df_axis[axis][i] for i in range(-n_split, 0, 1)])
            
            lx0 = df['Lx'].iloc[0]
            ly0 = df['Ly'].iloc[0]
            lz0 = df['Lz'].iloc[0]
            strain['x'] = (df['Lx'].to_numpy() - lx0) / lx0
            strain['y'] = (df['Ly'].to_numpy() - ly0) / ly0
            strain['z'] = (df['Lz'].to_numpy() - lz0) / lz0
            true_strain['x'] = np.log(1.0 + strain['x'])
            true_strain['y'] = np.log(1.0 + strain['y'])
            true_strain['z'] = np.log(1.0 + strain['z'])
            stress = df['f_pave[%i]' % (i+2)].to_numpy() * -1 * const.atm2pa * 1e-6  # atm -> MPa
            time = df['Time'].to_numpy()

            young_m[axis] = self.calc_tensile_modulus(stress, true_strain[axis], time, axis=axis, save=self.save_dir)
            poisson[axis] = self.calc_poisson_ratio(true_strain, time, axis=axis, save=self.save_dir)

        prop_data = {
            'tem_tensile_modulus': np.mean(list(young_m.values())),
            'tem_poisson_ratio': np.mean(list(poisson.values())),
 
            'tem_tensile_modulus_x': young_m['x'],
            'tem_poisson_ratio_x': poisson['x'],

            'tem_tensile_modulus_y': young_m['y'],
            'tem_poisson_ratio_y': poisson['y'],

            'tem_tensile_modulus_z': young_m['z'],
            'tem_poisson_ratio_z': poisson['z']
        }

        prop_data['tem_bulk_modulus'] = self.calc_bulk_mod(prop_data['tem_tensile_modulus'], prop_data['tem_poisson_ratio'])
        prop_data['tem_shear_modulus'] = self.calc_shear_mod(prop_data['tem_tensile_modulus'], prop_data['tem_poisson_ratio'])
        prop_data['tem_lame_constant'] = self.calc_lame_const(prop_data['tem_tensile_modulus'], prop_data['tem_poisson_ratio'])

        for ax in ['x', 'y', 'z']:
            prop_data['tem_bulk_modulus_%s' % ax] = self.calc_bulk_mod(prop_data['tem_tensile_modulus_%s' % ax], prop_data['tem_poisson_ratio_%s' % ax])
            prop_data['tem_shear_modulus_%s' % ax] = self.calc_shear_mod(prop_data['tem_tensile_modulus_%s' % ax], prop_data['tem_poisson_ratio_%s' % ax])
            prop_data['tem_lame_constant_%s' % ax] = self.calc_lame_const(prop_data['tem_tensile_modulus_%s' % ax], prop_data['tem_poisson_ratio_%s' % ax])
    
        return prop_data


    def calc_tensile_modulus(self, stress, strain, time, init_strain=0.01, last_strain=0.03, init2_strain=0.02, last2_strain=0.04,
                            axis='x', printout=False, save=None):

        """Fit axial stress against axial strain over the selected range.

        Parameters
        ----------
        stress : array_like
            Axial stress samples.
        strain : array_like
            Axial strain samples, dimensionless.
        time : array_like
            Thermo sample times in frame order.
        init_strain : float
            Lower absolute strain bound for the primary fit. Default is
            ``0.01``.
        last_strain : float
            Upper absolute strain bound for the primary fit. Default is
            ``0.03``.
        init2_strain : float
            Lower bound for the secondary strain range. Default is ``0.02``.
        last2_strain : float
            Upper bound for the secondary strain range. Default is ``0.04``.
        axis : {'x', 'y', 'z'}
            Applied deformation axis. Default is ``'x'``.
        printout : bool
            Enable printout when true. Default is ``False``.
        save : str or None
            Output directory for fit diagnostics when supplied. Default is
            ``None``.

        Returns
        -------
        float
            Young's modulus in the same units as stress.

        Raises
        ------
        ValueError
            If the primary strain bounds are invalid or exceed the available maximum strain.
        """
        if not (0 <= init_strain < last_strain):
            raise ValueError("Invalid strain range")

        if np.max(np.abs(strain)) < last_strain:
            raise ValueError("Insufficient maximum strain")

        init = np.where(abs(strain)>=init_strain)[0][0]
        last = np.where(abs(strain)<=last_strain)[0][-1] + 1
        # init2 = np.where(abs(strain)>=init2_strain)[0][0]
        # last2 = np.where(abs(strain)<=last2_strain)[0][-1] + 1

        res = np.polyfit(strain[init:last], stress[init:last], 1)
        y = np.poly1d(res)(strain[init:last])
        grad, k, r, p, std = stats.linregress(strain[init:last], stress[init:last])
        young = grad * 1e-3  # MPa -> GPa

        # res2 = np.polyfit(strain[init2:last2], stress[init2:last2], 1)
        # y2 = np.poly1d(res2)(strain[init2:last2])
        # grad2, k2, r2, p2, std2 = stats.linregress(strain[init2:last2], stress[init2:last2])
        # young2 = grad2 * 1e-3  # MPa -> GPa

        young_m = young # if young >= young2 else young2

        fig, ax = pp.subplots(figsize=(6, 6))
        ax.ticklabel_format(style="sci",  axis="y", scilimits=(0,0))
        ax.plot(strain, stress, linewidth=1.0)
        ax.plot(strain[init:last], y, linewidth=3.0)
        # ax.plot(strain[init2:last2], y2, linewidth=3.0)
        ax.set_xlabel('Strain', fontsize=12)
        ax.set_ylabel('Stress [MPa]', fontsize=12)

        output = 'Young\'s modulus (%s axis) = %f [GPa]\n' % (axis, young_m)

        if printout:
            pp.show()
            utils.radon_print(output, level=1)

        if save:
            if not os.path.exists(save):
                os.makedirs(save)
            fig.savefig(os.path.join(save, 'stress_strain_%s.png' % axis))
            with open(os.path.join(save, 'stress_strain_%s.txt' % axis), mode='w') as f:
                f.write(output)
            
        pp.close(fig)
        
        return young_m


    def calc_poisson_ratio(self, strain, time, axis='x', init_strain=0.01, last_strain=0.03, printout=False, save=None):
        """Estimate Poisson ratio from transverse and axial strains.

        Parameters
        ----------
        strain : dict
            Maps x, y, and z to aligned strain arrays.
        time : array_like
            Thermo sample times in frame order.
        axis : {'x', 'y', 'z'}
            Applied deformation axis. Default is ``'x'``.
        init_strain : float
            Lower absolute strain bound for the primary fit. Default is
            ``0.01``.
        last_strain : float
            Upper absolute strain bound for the primary fit. Default is
            ``0.03``.
        printout : bool
            Enable printout when true. Default is ``False``.
        save : str or None
            Output directory for fit diagnostics when supplied. Default is
            ``None``.

        Returns
        -------
        float
            Dimensionless Poisson ratio.

        Raises
        ------
        ValueError
            If the primary strain bounds are invalid or exceed the available maximum strain.
        """
        if not (0 <= init_strain < last_strain):
            raise ValueError("Invalid strain range")

        if np.max(np.abs(strain[axis])) < last_strain:
            raise ValueError("Insufficient maximum strain")

        if axis == 'x':
            axis1 = 'y'
            axis2 = 'z'
        elif axis == 'y':
            axis1 = 'x'
            axis2 = 'z'
        elif axis == 'z':
            axis1 = 'x'
            axis2 = 'y'

        init = np.where(abs(strain[axis])>=init_strain)[0][0]
        last = np.where(abs(strain[axis])<=last_strain)[0][-1] + 1

        poisson_ratio1 = -stats.linregress(
            strain[axis][init:last],
            strain[axis1][init:last]
        ).slope

        poisson_ratio2 = -stats.linregress(
            strain[axis][init:last],
            strain[axis2][init:last]
        ).slope

        poisson_ratio = (poisson_ratio1 + poisson_ratio2) / 2

        # with np.errstate(divide='ignore', invalid='ignore'):
        #     poisson_axis1 = -1 * strain[axis1] / strain[axis]
        #     poisson_axis2 = -1 * strain[axis2] / strain[axis]
        #     poisson = -1 * ((strain[axis1]+strain[axis2])/2) / strain[axis]
        
        # time = time * 1e-3  # fs -> ps
        # poisson_ratio = np.nanmean(poisson[init:last])
        # poisson_ratio1 = np.nanmean(poisson_axis1[init:last])
        # poisson_ratio2 = np.nanmean(poisson_axis2[init:last])

        fig, ax = pp.subplots(figsize=(6, 6))
        ax.ticklabel_format(style="sci",  axis="y", scilimits=(0,0))
        ax.scatter(
            strain[axis][init:last],
            strain[axis1][init:last],
            s=5,
            label=axis1
        )
        ax.scatter(
            strain[axis][init:last],
            strain[axis2][init:last],
            s=5,
            label=axis2
        )       
        ax.set_xlabel('Axial strain', fontsize=12)
        ax.set_ylabel('Transverse strain', fontsize=12)
        ax.legend()

        output = 'Poisson\'s ratio (tensile in %s axis) = %f\n' % (axis, poisson_ratio)
        output += 'Poisson\'s ratio %s (tensile in %s axis) = %f\n' % (axis1, axis, poisson_ratio1)
        output += 'Poisson\'s ratio %s (tensile in %s axis) = %f' % (axis2, axis, poisson_ratio2)

        if printout:
            pp.show()
            utils.radon_print(output, level=1)

        if save:
            if not os.path.exists(save):
                os.makedirs(save)
            fig.savefig(os.path.join(save, 'poisson_ratio_%s.png' % axis))
            with open(os.path.join(save, 'poisson_ratio_%s.txt' % axis), mode='w') as f:
                f.write(output)
            
        pp.close(fig)

        return poisson_ratio


    def calc_bulk_mod(self, young, poisson):
        """Calculate the isotropic bulk modulus.

        Parameters
        ----------
        young : float
            Young's modulus.
        poisson : float
            Dimensionless Poisson ratio.

        Returns
        -------
        float
            Elastic coefficient in the same units as young.
        """
        bulk = young / (3*(1-2*poisson))
        return bulk


    def calc_shear_mod(self, young, poisson):
        """Calculate the isotropic shear modulus.

        Parameters
        ----------
        young : float
            Young's modulus.
        poisson : float
            Dimensionless Poisson ratio.

        Returns
        -------
        float
            Elastic coefficient in the same units as young.
        """
        shear = young / (2*(1+poisson))
        return shear


    def calc_lame_const(self, young, poisson):
        """Calculate the first isotropic Lamé parameter.

        Parameters
        ----------
        young : float
            Young's modulus.
        poisson : float
            Dimensionless Poisson ratio.

        Returns
        -------
        float
            Elastic coefficient in the same units as young.
        """
        lame = young*poisson / ((1+poisson)*(1-2*poisson))
        return lame



# EXPERIMENTAL
class NEMD_uniaxial_tensile(NEMD_tensile):
    """Configure experimental staged uniaxial deformation.

    Preset of uniaxial tension by NEMD

    See ``NEMD_tensile`` for inherited methods and constructor parameters.

    Notes
    -----
    This API is under development.
    """
    def exec(self, confId=0, step=50000000, time_step=1.0, scale=5.0, axis='x', n_split=1, temp=300.0, f_temp=None, press=1.0, f_press=None,
                omp=1, mpi=1, gpu=0, intel='auto', opt='auto', **kwargs):
        """Run the selected experimental uniaxial deformation workflow.

        NEMD simulation of uniaxial extension with NPT ensemble

        Parameters
        ----------
        confId : int
            Target conformer ID. Default is ``0``.
        step : int
            Number of MD steps. Default is ``50000000``.
        time_step : float
            Integration step in femtoseconds. Default is ``1.0``.
        scale : float
            Axial cell-length factor. Default is ``5.0``.
        axis : {'x', 'y', 'z'}
            Axis of uniaxial extension (str, x, y, or z). Default is ``'x'``.
        n_split : int
            Number of stages or segments combined in the operation. Default is
            ``1``.
        temp : float
            Initial temperature (float, K). Default is ``300.0``.
        f_temp : float or None
            Final temperature (float or None, K). Default is ``None``.
        press : float
            Starting pressure in atmospheres. Default is ``1.0``.
        f_press : float or None
            Final pressure (float or None, atm). Default is ``None``.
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
            Forwarded to ``self.uniaxial``.

        Returns
        -------
        rdkit.Chem.Mol
            Molecule produced by the workflow.

        Notes
        -----
        The workflow writes LAMMPS input files and deformation outputs.
        """
        utils.MolToPDBFile(self.mol, os.path.join(self.work_dir, self.pdb_file))
        lmp = lammps.LAMMPS(work_dir=self.work_dir, solver_path=self.solver_path)
        lmp.make_dat(self.mol, file_name=self.dat_file, confId=confId)

        md = self.uniaxial(step=step, time_step=time_step, scale=scale, axis=axis, n_split=n_split,
                        temp=temp, f_temp=f_temp, press=press, f_press=f_press, **kwargs)

        self.mol = lmp.run(md, mol=self.mol, confId=confId, input_file=self.in_file[axis], last_str=self.last_str[axis],
                            last_data=self.last_data[axis], omp=omp, mpi=mpi, gpu=gpu, intel=intel)
        utils.MolToJSON(self.mol, os.path.join(self.save_dir, self.json_file[axis]))

        return self.mol


    def make_lammps_input(self, confId=0, step=50000000, time_step=1.0, scale=5.0, axis='x', n_split=1,
                temp=300.0, f_temp=None, press=1.0, f_press=None, omp=1, mpi=1, gpu=0, intel='auto', **kwargs):

        """Write the LAMMPS input files for the requested deformation.

        Parameters
        ----------
        confId : int
            RDKit conformer ID. Default is ``0``.
        step : int
            Number of simulation or workflow steps. Default is ``50000000``.
        time_step : float or None
            Integration step in femtoseconds for real units. Default is
            ``1.0``.
        scale : float
            Axial cell-length factor. Default is ``5.0``.
        axis : {'x', 'y', 'z'}
            Cartesian direction associated with the operation. Default is
            ``'x'``.
        n_split : int
            Number of stages or segments combined in the operation. Default is
            ``1``.
        temp : float
            Temperature in kelvin. Default is ``300.0``.
        f_temp : float or None
            Final thermostat temperature in kelvin. None uses the starting
            temperature where a ramp is configured. Default is ``None``.
        press : float
            Starting pressure in atmospheres. Default is ``1.0``.
        f_press : float or None
            Final pressure in atmospheres. None uses the starting pressure
            where a ramp is configured. Default is ``None``.
        omp : int
            Number of OpenMP threads requested. Default is ``1``.
        mpi : int
            Number of MPI processes requested. Default is ``1``.
        gpu : int
            GPU count requested from the backend. Default is ``0``.
        intel : str or None
            LAMMPS Intel accelerator selection. Default is ``'auto'``.
        **kwargs : dict
            Forwarded to ``self.uniaxial``.

        Returns
        -------
        bool
            True after writing the inputs.
        """
        utils.MolToPDBFile(self.mol, os.path.join(self.work_dir, self.pdb_file))
        lmp = lammps.LAMMPS(work_dir=self.work_dir, solver_path=self.solver_path)
        lmp.make_dat(self.mol, file_name=self.dat_file, confId=confId)

        md = self.uniaxial(step=step, time_step=time_step, scale=scale, axis=axis, n_split=n_split,
                        temp=temp, f_temp=f_temp, press=press, f_press=f_press, **kwargs)
        lmp.make_input(md, file_name=self.in_file[axis])

        return True


# EXPERIMENTAL
class NEMD_uniaxial_tensile_rough(NEMD_tensile):
    """Configure the development variant of the uniaxial deformation workflow.

    Preset of uniaxial tension by NEMD

    See ``NEMD_tensile`` for inherited methods and constructor parameters.

    Notes
    -----
    This API is under development.
    """
    def exec(self, confId=0, step=50000000, time_step=1.0, scale=5.0, axis='x', n_split=1, temp=300.0, f_temp=None, press=1.0, f_press=None,
                omp=1, mpi=1, gpu=0, intel='auto', opt='auto', **kwargs):
        """Run the selected experimental uniaxial deformation workflow.

        NEMD simulation of uniaxial extension with NPT ensemble

        Parameters
        ----------
        confId : int
            Target conformer ID. Default is ``0``.
        step : int
            Number of MD steps. Default is ``50000000``.
        time_step : float
            Integration step in femtoseconds. Default is ``1.0``.
        scale : float
            Axial cell-length factor. Default is ``5.0``.
        axis : {'x', 'y', 'z'}
            Axis of uniaxial extension (str, x, y, or z). Default is ``'x'``.
        n_split : int
            Number of stages or segments combined in the operation. Default is
            ``1``.
        temp : float
            Initial temperature (float, K). Default is ``300.0``.
        f_temp : float or None
            Final temperature (float or None, K). Default is ``None``.
        press : float
            Starting pressure in atmospheres. Default is ``1.0``.
        f_press : float or None
            Final pressure (float or None, atm). Default is ``None``.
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
            Forwarded to ``self.uniaxial``.

        Returns
        -------
        rdkit.Chem.Mol
            Molecule produced by the workflow.

        Notes
        -----
        The workflow writes LAMMPS input files and deformation outputs.
        """
        utils.MolToPDBFile(self.mol, os.path.join(self.work_dir, self.pdb_file))
        lmp = lammps.LAMMPS(work_dir=self.work_dir, solver_path=self.solver_path)
        lmp.make_dat(self.mol, file_name=self.dat_file, confId=confId)

        md = self.uniaxial(step=step, time_step=time_step, scale=scale, axis=axis, n_split=n_split,
                        temp=temp, f_temp=f_temp, press=press, f_press=f_press, **kwargs)
        md.pair_style = 'lj/charmm/coul/charmm'
        md.kspace_style = 'none'
        md.kspace_style_accuracy = ''

        self.mol = lmp.run(md, mol=self.mol, confId=confId, input_file=self.in_file[axis], last_str=self.last_str[axis],
                            last_data=self.last_data[axis], omp=omp, mpi=mpi, gpu=gpu, intel=intel)
        utils.MolToJSON(self.mol, os.path.join(self.save_dir, self.json_file[axis]))

        return self.mol


    def make_lammps_input(self, confId=0, step=50000000, time_step=1.0, scale=5.0, axis='x', n_split=1,
                temp=300.0, f_temp=None, press=1.0, f_press=None, omp=1, mpi=1, gpu=0, intel='auto', **kwargs):

        """Write the LAMMPS input files for the requested deformation.

        Parameters
        ----------
        confId : int
            RDKit conformer ID. Default is ``0``.
        step : int
            Number of simulation or workflow steps. Default is ``50000000``.
        time_step : float or None
            Integration step in femtoseconds for real units. Default is
            ``1.0``.
        scale : float
            Axial cell-length factor. Default is ``5.0``.
        axis : {'x', 'y', 'z'}
            Cartesian direction associated with the operation. Default is
            ``'x'``.
        n_split : int
            Number of stages or segments combined in the operation. Default is
            ``1``.
        temp : float
            Temperature in kelvin. Default is ``300.0``.
        f_temp : float or None
            Final thermostat temperature in kelvin. None uses the starting
            temperature where a ramp is configured. Default is ``None``.
        press : float
            Starting pressure in atmospheres. Default is ``1.0``.
        f_press : float or None
            Final pressure in atmospheres. None uses the starting pressure
            where a ramp is configured. Default is ``None``.
        omp : int
            Number of OpenMP threads requested. Default is ``1``.
        mpi : int
            Number of MPI processes requested. Default is ``1``.
        gpu : int
            GPU count requested from the backend. Default is ``0``.
        intel : str or None
            LAMMPS Intel accelerator selection. Default is ``'auto'``.
        **kwargs : dict
            Forwarded to ``self.uniaxial``.

        Returns
        -------
        bool
            True after writing the inputs.
        """
        utils.MolToPDBFile(self.mol, os.path.join(self.work_dir, self.pdb_file))
        lmp = lammps.LAMMPS(work_dir=self.work_dir, solver_path=self.solver_path)
        lmp.make_dat(self.mol, file_name=self.dat_file, confId=confId)

        md = self.uniaxial(step=step, time_step=time_step, scale=scale, axis=axis, n_split=n_split,
                        temp=temp, f_temp=f_temp, press=press, f_press=f_press, **kwargs)
        md.pair_style = 'lj/charmm/coul/charmm'
        md.kspace_style = 'none'
        md.kspace_style_accuracy = ''
        lmp.make_input(md, file_name=self.in_file[axis])

        return True


def restore(save_dir, axis='x', idx=0, **kwargs):
    """Restore a saved development deformation structure.

    Parameters
    ----------
    save_dir : str or None
        Directory for saved results.
    axis : {'x', 'y', 'z'}
        Cartesian direction associated with the operation. Default is ``'x'``.
    idx : int or None
        Index used to select or name the corresponding simulation output.
        Default is ``0``.
    **kwargs : dict
        Accepted by the signature and unused in this implementation.

    Returns
    -------
    rdkit.Chem.Mol or None
        Restored molecule when the configured saved structure exists.
    """
    js = os.path.join(save_dir, 'nemd_tensile_%s_%i_last.json' % (axis, idx))
    mol = utils.JSONToMol(js)
    return mol


def helper_options():
    """Return the defaults recognized by the pipeline helper.

    Returns
    -------
    dict
        Options specific to the deformation workflow.
    """
    op = {'check_tensile': False}
    return op

