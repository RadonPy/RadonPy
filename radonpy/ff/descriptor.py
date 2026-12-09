#  Copyright (c) 2026. RadonPy developers. All rights reserved.
#  Use of this source code is governed by a BSD-3-style
#  license that can be found in the LICENSE file.

# ******************************************************************************
# ff.descriptor module
# ******************************************************************************

"""Represent force-field parameter distributions with statistical and kernel
descriptors.
"""
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from matplotlib import pyplot as plt
import multiprocessing as MP
import concurrent.futures as confu
from rdkit import Chem
from ..core import poly, utils, const

mic_avail = True
try:
    from minepy import MINE
except ImportError:
    mic_avail = False


__version__ = '1.0b2'


class FF_descriptor():
    """Configure descriptors for force-field parameter distributions.

    Parameters
    ----------
    ff : object
        Force-field object with parameter tables and molecule assignment
        support.
    charge_max : float
        Upper charge value used to set the scaling range. Default is ``1.0``.
    charge_min : float
        Lower charge value used to set the scaling range. Default is ``-1.0``.
    polar : bool
        Include the polar term derived from the absolute difference in partial
        atomic charges across a bond. Default is ``True``.
    polar_max : float
        Upper bound for polar-term scaling. Default is ``2.0``.
    deuterium : bool
        Include the deuterium mass among the evaluation centers. Default is
        ``False``.
    si : bool
        Include the silicon mass among the evaluation centers. Default is
        ``False``.
    stats : sequence of str
        Statistics to emit per parameter. Supported names include mean, var,
        std, sd, skew, skewness, kurt, kurtosis, max, min, and moment_N.
        Default is ``['mean', 'std', 'max', 'min']``.
    df : bool
        Format parallel descriptor results as pandas DataFrames when true.
        Default is ``True``.
    **kwargs : dict
        Read nk (20), s (None), s_mass (0.05), mu (None), and mu_mass (None)
        for kernel center and bandwidth settings.

    Notes
    -----
    Feature order follows ``get_param_list``. Name methods supply labels in the
    order used by the batch wrappers.
    """
    def __init__(self, ff, charge_max=1.0, charge_min=-1.0, polar=True, polar_max=2.0, deuterium=False, si=False,
                stats=['mean', 'std', 'max', 'min'], df=True, **kwargs):
        """Initialize FF_descriptor. See the class docstring for parameters."""
        ignore_pt = ['hw', 'n4', 'nx', 'ny', 'nz', 'n+']
        self.ff = ff
        self.polar = polar
        self.deuterium = deuterium
        self.si = si
        self.stats = stats
        self.df = df

        # Get FF parameter list
        self.ff_mass = [1.008, 12.011, 14.007, 15.999, 18.998, 30.974, 32.067, 35.453, 79.904, 126.904] # H,C,N,O,F,P,S,Cl,Br,I
        if deuterium:
            self.ff_mass.append(2.014)
        if si:
            self.ff_mass.append(28.086)
        self.ff_mass.sort()

        self.ff_epsilon = []
        self.ff_sigma = []
        for key, val in ff.param.pt.items():
            if key in ignore_pt: continue
            self.ff_epsilon.append(val.epsilon)
            self.ff_sigma.append(val.sigma)

        self.ff_k_bond = []
        self.ff_r0 = []
        for val in ff.param.bt.values():
            if val.k < 20: continue
            self.ff_k_bond.append(val.k)
            self.ff_r0.append(val.r0)

        self.ff_k_ang = []
        self.ff_theta0 = []
        for val in ff.param.at.values():
            if val.k < 20: continue
            self.ff_k_ang.append(val.k)
            self.ff_theta0.append(val.theta0)

        self.ff_k_dih = []
        self.ff_phi0 = []
        for val in ff.param.dt.values():
            idx = np.argmax(val.k)
            self.ff_k_dih.append(val.k[idx])
            #self.ff_phi0.append(val.d[idx])

        # Set scaling factors
        self.mass_scale    = self.min_max_scale(self.ff_mass)
        self.charge_scale  = self.min_max_scale([charge_max, charge_min])
        self.epsilon_scale = self.min_max_scale(self.ff_epsilon)
        self.sigma_scale   = self.min_max_scale(self.ff_sigma)
        self.k_bond_scale  = self.min_max_scale(self.ff_k_bond)
        self.r0_scale      = self.min_max_scale(self.ff_r0)
        self.polar_scale   = self.min_max_scale([0.0, polar_max])
        self.k_ang_scale   = self.min_max_scale(self.ff_k_ang)
        self.theta0_scale  = self.min_max_scale(self.ff_theta0)
        self.k_dih_scale   = self.min_max_scale(self.ff_k_dih)
        #self.phi0_scale    = self.min_max_scale(self.ff_phi0)

        self.nk = kwargs.get('nk', 20)
        self.s = kwargs.get('s', None)
        self.s_mass = kwargs.get('s_mass', 0.05)
        self.mu = kwargs.get('mu', None)
        self.mu_mass = kwargs.get('mu_mass', None)
        

    def _setup(self):
        # Setting sigma
        """Resolve kernel bandwidths and centers from the current configuration.

        Returns
        -------
        tuple
            Non-mass bandwidths, mass bandwidth, non-mass centers, and mass
            centers, in that order.
        """
        if self.s is None:
            if self.polar:
                s = np.array([1/self.nk/np.sqrt(2)]*9)
            else:
                s = np.array([1/self.nk/np.sqrt(2)]*8)
        elif isinstance(self.s, float):
            if self.polar:
                s = np.array([self.s]*9)
            else:
                s = np.array([self.s]*8)
        else:
            s = self.s

        # Setting sigma_mass
        s_mass = self.s_mass

        # Setting mu
        if self.mu is None:
            if self.polar:
                mu = np.zeros((9, self.nk))
            else:
                mu = np.zeros((8, self.nk))
            mu[:][:] = np.linspace(0.0, 1.0, self.nk*2+1)[1:-1:2]
        else:
            mu = self.mu

        # Setting mu_mass
        if self.mu_mass is None:
            mu_mass = self.mass_scale.scale(self.ff_mass)
        else:
            mu_mass = self.mu_mass

        return s, s_mass, mu, mu_mass


    def get_param_list(self, mol, ignoreH=False):
        """Extract force-field parameters from atoms, bonds, angles, and
        dihedrals.

        Parameters
        ----------
        mol : rdkit.Chem.Mol
            Molecule with force-field atom and bond properties, and assigned
            angle and torsion records.
        ignoreH : bool
            Exclude hydrogen-containing contributions when true. Default is
            ``False``.

        Returns
        -------
        tuple of numpy.ndarray
            One one-dimensional array per feature, in order: mass, charge,
            Lennard-Jones epsilon and sigma, bond force constant and length,
            optional polar contribution (the absolute difference in partial
            atomic charges across a bond), angle force constant and angle, and
            torsion force constant. The tuple contains ten arrays with polar
            enabled and nine otherwise.

        Notes
        -----
        Hydrogen filtering applies to atoms and bonded terms.
        For each dihedral, the largest force constant is selected
        from its Fourier terms, regardless of the multiplicity.
        """
        mass = []
        charge = []
        sigma = []
        epsilon = []
        for atom in mol.GetAtoms():
            if ignoreH and atom.GetSymbol() == 'H':
                continue
            mass.append(atom.GetMass())
            charge.append(atom.GetDoubleProp('AtomicCharge'))
            epsilon.append(atom.GetDoubleProp('ff_epsilon'))
            sigma.append(atom.GetDoubleProp('ff_sigma'))

        k_bond = []
        r0 = []
        polar = []
        for b in mol.GetBonds():
            if ignoreH and (b.GetBeginAtom().GetSymbol() == 'H' or b.GetEndAtom().GetSymbol() == 'H'):
                continue
            k_bond.append(b.GetDoubleProp('ff_k'))
            r0.append(b.GetDoubleProp('ff_r0'))
            if self.polar:
                polar.append(abs(b.GetBeginAtom().GetDoubleProp('AtomicCharge')-b.GetEndAtom().GetDoubleProp('AtomicCharge')))

        k_ang = []
        theta0 = []
        for ang in mol.angles.values():
            if ignoreH and (mol.GetAtomWithIdx(ang.a).GetSymbol() == 'H' or
                mol.GetAtomWithIdx(ang.b).GetSymbol() == 'H' or mol.GetAtomWithIdx(ang.c).GetSymbol() == 'H'):
                continue
            k_ang.append(ang.ff.k)
            theta0.append(ang.ff.theta0)

        k_dih = []
        #phi0 = []
        for dih in mol.dihedrals.values():
            if ignoreH and (mol.GetAtomWithIdx(dih.a).GetSymbol() == 'H' or mol.GetAtomWithIdx(dih.b).GetSymbol() == 'H' or
                mol.GetAtomWithIdx(dih.c).GetSymbol() == 'H' or mol.GetAtomWithIdx(dih.d).GetSymbol() == 'H'):
                continue
            idx = np.argmax(dih.ff.k)
            k_dih.append(dih.ff.k[idx])
            #phi0.append(dih.ff.d[idx])

        if self.polar:
            return np.array(mass), np.array(charge), np.array(epsilon), np.array(sigma), np.array(k_bond), np.array(r0), np.array(polar), np.array(k_ang), np.array(theta0), np.array(k_dih)
        else:
            return np.array(mass), np.array(charge), np.array(epsilon), np.array(sigma), np.array(k_bond), np.array(r0), np.array(k_ang), np.array(theta0), np.array(k_dih)


    def get_param_mp(self, smiles, mp=None, cyclic=10, ignoreH=False):

        """Build a NaN-padded parameter tensor for a batch of SMILES.

        Parameters
        ----------
        smiles : sequence of str
            SMILES strings submitted to the parameter extraction workers.
        mp : int or None
            Number of worker processes. Default is ``None``.
        cyclic : int
            Repeat-unit count given to the cyclic oligomer builder. Default is
            ``10``.
        ignoreH : bool, default=False
            Exclude hydrogen atoms and bonded terms involving
            hydrogen atoms from the extracted parameters.

        Returns
        -------
        parameters : numpy.ndarray
            Min-max-scaled force-field parameters with shape
            (n_successful, n_features, max_terms).
            The number of feature channels is ten when polar
            is enabled and nine otherwise. Shorter parameter
            sequences are padded with NaN.

        failed_smiles : numpy.ndarray
            Input SMILES corresponding to all-NaN parameter
            arrays removed from the output.

        Notes
        -----
        Uses spawned worker processes and preserves input
        order among successful molecules. An empty input
        returns an array of shape (0, n_features, 0) and
        an empty array of failed SMILES.
        """
        smiles = list(smiles)
        n_features = 10 if self.polar else 9

        # Handle an empty input batch
        if not smiles:
            return (
                np.empty((0, n_features, 0), dtype=float),
                np.array([], dtype=str)
            )

        if mp is None:
            mp = utils.cpu_count()

        c = utils.picklable_const()

        args = [
            [smi, cyclic, ignoreH, self, c]
            for smi in smiles
        ]

        with confu.ProcessPoolExecutor(
            max_workers=mp,
            mp_context=MP.get_context('spawn')
        ) as executor:
            results = list(
                executor.map(get_param_mp_wrapper, args)
            )

        # NaN padding for ff parameter dataset
        p_len = max(
            1,
            max(len(values)
                for row in results
                for values in row)
        )

        p_list = np.full(
            (len(results), n_features, p_len),
            np.nan,
            dtype=float
        )

        for i, row in enumerate(results):
            for j, values in enumerate(row):
                p_list[i, j, :len(values)] = values

        # Remove all-NaN molecules
        failed = np.isnan(p_list).all(axis=(1, 2))

        smi_list = np.asarray(smiles)[failed]
        p_list = p_list[~failed]

        return p_list, smi_list


    def ff_summary_statistics(self, mols, ratio=None, ignoreH=False):

        """Calculate per-parameter distribution statistics for molecules or a
        mixture.

        Parameters
        ----------
        mols : rdkit.Chem.Mol or sequence of rdkit.Chem.Mol
            Parameterized molecule or mixture components.
        ratio : array_like or None
            One weight per component. None assigns equal input weights. Default
            is ``None``.
        ignoreH : bool
            Exclude hydrogen-containing contributions when true. Default is
            ``False``.

        Returns
        -------
        numpy.ndarray
            One-dimensional vector in feature-major and statistic-minor order.
            See ``ffss_desc_names`` for labels.

        Notes
        -----
        Weights are assigned to each term and normalized separately for atoms,
        bonds, angles, and torsions. The variance uses the implemented n/(n−1)
        correction. SciPy skew and kurtosis are unweighted.
        """
        if type(mols) is Chem.Mol:
            mols = [mols]

        if ratio is None:
            ratio = np.array([1]*len(mols))

        mass    = np.array([])
        charge  = np.array([])
        epsilon = np.array([])
        sigma   = np.array([])
        k_bond  = np.array([])
        r0      = np.array([])
        polar   = np.array([])
        k_ang   = np.array([])
        theta0  = np.array([])
        k_dih   = np.array([])
        w_atom  = np.array([])
        w_bond  = np.array([])
        w_angle = np.array([])
        w_dih   = np.array([])

        # Get FF parameters of molecules
        for i, mol in enumerate(mols):
            if self.polar:
                m, q, eps, sig, kb, r, pol, ka, th, kd = self.get_param_list(mol, ignoreH=ignoreH)
            else:
                m, q, eps, sig, kb, r, ka, th, kd = self.get_param_list(mol, ignoreH=ignoreH)
            mass    = np.hstack((mass, m))
            charge  = np.hstack((charge, q))
            epsilon = np.hstack((epsilon, eps))
            sigma   = np.hstack((sigma, sig))
            k_bond  = np.hstack((k_bond, kb))
            r0      = np.hstack((r0, r))
            if self.polar: polar = np.hstack((polar, pol))
            k_ang   = np.hstack((k_ang, ka))
            theta0  = np.hstack((theta0, th))
            k_dih   = np.hstack((k_dih, kd))

            w_atom  = np.hstack((w_atom,  np.array([ratio[i]]*len(m))))
            w_bond  = np.hstack((w_bond,  np.array([ratio[i]]*len(kb))))
            w_angle = np.hstack((w_angle, np.array([ratio[i]]*len(ka))))
            w_dih   = np.hstack((w_dih,   np.array([ratio[i]]*len(kd))))

        # Scaling weights
        w_atom  = w_atom / np.sum(w_atom)
        w_bond  = w_bond / np.sum(w_bond)
        w_angle = w_angle / np.sum(w_angle)
        w_dih   = w_dih / np.sum(w_dih)

        # Calculate summary statistics
        desc = []
        if self.polar:
            feature = [mass, charge, epsilon, sigma, k_bond, r0, polar, k_ang, theta0, k_dih]
            weights = [w_atom, w_atom, w_atom, w_atom, w_bond, w_bond, w_bond, w_angle, w_angle, w_dih]
        else:
            feature = [mass, charge, epsilon, sigma, k_bond, r0, k_ang, theta0, k_dih]
            weights = [w_atom, w_atom, w_atom, w_atom, w_bond, w_bond, w_angle, w_angle, w_dih]

        for f, w in zip(feature, weights):
            ave = np.average(f, weights=w)
            var = np.average((f-ave)**2, weights=w)*(len(f)/(len(f)-1))
            for s in self.stats:
                if s == 'mean':
                    desc.append(ave)
                elif s == 'var':
                    desc.append(var)
                elif s == 'std' or s == 'sd':
                    desc.append(np.sqrt(var))
                elif s == 'skew' or s == 'skewness':
                    desc.append(skew(f))
                    #desc.append(np.average(((f-ave)/np.sqrt(var))**3, weights=w))
                elif s == 'kurt' or s == 'kurtosis':
                    desc.append(kurtosis(f))
                    #desc.append(np.average(((f-ave)/np.sqrt(var))**4, weights=w))
                elif s.find('moment_') == 0:
                    k = int(s.split('_')[1])
                    desc.append(np.average(((f-ave)/np.sqrt(var))**k, weights=w))
                elif s == 'max':
                    desc.append(np.max(f))
                elif s == 'min':
                    desc.append(np.min(f))

        return np.array(desc)


    def ffss_mp(self, smiles, ratio=None, mp=None, cyclic=10, ignoreH=False):

        """Compute force-field summary descriptors for a batch of SMILES.

        Parameters
        ----------
        smiles : sequence or pandas.Series
            SMILES strings, or nested SMILES sequences for mixtures.
        ratio : array_like or None
            One composition vector per input entry. None selects the worker's
            default composition.
        mp : int or None
            Number of spawned workers. None uses the available CPU count.
            Default is ``None``.
        cyclic : int
            Repeat-unit count given to the cyclic oligomer builder. Default is
            ``10``.
        ignoreH : bool
            Exclude hydrogen-containing contributions when true. Default is
            ``False``.

        Returns
        -------
        pandas.DataFrame or iterator
            If df was enabled, a table with ``ffss_desc_names`` columns and the
            input Series index when present. Otherwise, an iterator over worker
            results.
        """
        if ratio is None:
            ratio = np.array([None]*len(smiles))
        if mp is None:
            mp = utils.cpu_count()

        c = utils.picklable_const()
        args = [[smi, ratio[i], cyclic, ignoreH, self, c] for i, smi in enumerate(smiles)]

        with confu.ProcessPoolExecutor(max_workers=mp, mp_context=MP.get_context('spawn')) as executor:
            results = executor.map(ffss_mp_wrapper, args)

        if self.df:
            if isinstance(smiles, pd.Series):
                desc_df = pd.DataFrame(results, columns=self.ffss_desc_names(), index=smiles.index)
            else:
                desc_df = pd.DataFrame(results, columns=self.ffss_desc_names())
            return desc_df
        else:
            return results


    def ffss_desc_names(self):
        """Return names in feature-major and statistic-minor order.

        Returns
        -------
        list of str
            One name per configured parameter and statistic.
        """
        desc_names = []
        if self.polar:
            param_list = ['mass', 'charge', 'epsilon', 'sigma', 'k_bond', 'r0', 'polar', 'k_angle', 'theta0', 'k_dih']
        else:
            param_list = ['mass', 'charge', 'epsilon', 'sigma', 'k_bond', 'r0', 'k_angle', 'theta0', 'k_dih']

        for param in param_list:
            for st in self.stats:
                desc_names.append('%s_%s' % (param, st))

        return desc_names


    def ff_kernel_mean(self, mols, ratio=None, nk=None, kernel=None, s=None, s_mass=None, mu=None, mu_mass=None, ignoreH=False):
        """Compute kernel means of scaled force-field parameter distributions.

        Parameters
        ----------
        mols : rdkit.Chem.Mol or sequence of rdkit.Chem.Mol
            Parameterized molecule or mixture components.
        ratio : array_like or None
            Composition weights, normalized within each kind of interaction.
            Default is ``None``.
        nk : int or None
            Number of evaluation centers per non-mass feature. None retains the
            configured count. Default is ``None``.
        kernel : callable or None
            Kernel evaluated at each scaled center. None uses Gaussian. Default
            is ``None``.
        s : float, list or None
            Bandwidth override for the non-mass features. Default is ``None``.
        s_mass : float or list or None
            Bandwidth override for mass. Default is ``None``.
        mu : sequence or None
            Centers for the non-mass features in scaled coordinates. Default is
            ``None``.
        mu_mass : array_like or None
            Centers for the mass feature in scaled coordinates. Default is
            ``None``.
        ignoreH : bool
            Exclude hydrogen-containing contributions when true. Default is
            ``False``.

        Returns
        -------
        numpy.ndarray
            Concatenated kernel means in parameter order. Mass contributes one
            entry per configured mass center and each other feature contributes
            one entry per assigned center.

        Notes
        -----
        Integer nk and supported bandwidth or center overrides update the
        descriptor instance for later calls.
        """
        setup_flag = False
        if kernel is None:
            kernel = self.Gaussian

        if type(nk) is int:
            self.nk = nk

        if isinstance(s, float) or isinstance(s, list):
            self.s = s

        if isinstance(s_mass, float) or isinstance(s_mass, list):
            self.s_mass = s_mass

        if mu is not None:
            self.mu = mu

        if mu_mass is not None:
            self.mu_mass = mu_mass

        s, s_mass, mu, mu_mass = self._setup()

        if type(mols) is Chem.Mol:
            mols = [mols]

        if ratio is None:
            ratio = np.array([1]*len(mols))

        mass    = np.array([])
        charge  = np.array([])
        epsilon = np.array([])
        sigma   = np.array([])
        k_bond  = np.array([])
        r0      = np.array([])
        polar   = np.array([])
        k_ang   = np.array([])
        theta0  = np.array([])
        k_dih   = np.array([])
        w_atom  = np.array([])
        w_bond  = np.array([])
        w_angle = np.array([])
        w_dih   = np.array([])

        # Get FF parameters of molecules
        for i, mol in enumerate(mols):
            if self.polar:
                m, q, eps, sig, kb, r, pol, ka, th, kd = self.get_param_list(mol, ignoreH=ignoreH)
            else:
                m, q, eps, sig, kb, r, ka, th, kd = self.get_param_list(mol, ignoreH=ignoreH)
            mass    = np.hstack((mass, m))
            charge  = np.hstack((charge, q))
            epsilon = np.hstack((epsilon, eps))
            sigma   = np.hstack((sigma, sig))
            k_bond  = np.hstack((k_bond, kb))
            r0      = np.hstack((r0, r))
            if self.polar: polar = np.hstack((polar, pol))
            k_ang   = np.hstack((k_ang, ka))
            theta0  = np.hstack((theta0, th))
            k_dih   = np.hstack((k_dih, kd))

            w_atom  = np.hstack((w_atom,  np.array([ratio[i]]*len(m))))
            w_bond  = np.hstack((w_bond,  np.array([ratio[i]]*len(kb))))
            w_angle = np.hstack((w_angle, np.array([ratio[i]]*len(ka))))
            w_dih   = np.hstack((w_dih,   np.array([ratio[i]]*len(kd))))

        # Min-max scaling the FF parameters
        mass    = self.mass_scale.scale(mass)
        charge  = self.charge_scale.scale(charge)
        epsilon = self.epsilon_scale.scale(epsilon)
        sigma   = self.sigma_scale.scale(sigma)
        k_bond  = self.k_bond_scale.scale(k_bond)
        r0      = self.r0_scale.scale(r0)
        if self.polar: polar = self.polar_scale.scale(polar)
        k_ang   = self.k_ang_scale.scale(k_ang)
        theta0  = self.theta0_scale.scale(theta0)
        k_dih   = self.k_dih_scale.scale(k_dih)

        # Calculate kernel mean
        if self.polar:
            mass_km    = self.kernel_mean(mass,    kernel, mu_mass, weights=w_atom,  sigma=s_mass)
            charge_km  = self.kernel_mean(charge,  kernel, mu[0],   weights=w_atom,  sigma=s[0])
            epsilon_km = self.kernel_mean(epsilon, kernel, mu[1],   weights=w_atom,  sigma=s[1])
            sigma_km   = self.kernel_mean(sigma,   kernel, mu[2],   weights=w_atom,  sigma=s[2])
            k_bond_km  = self.kernel_mean(k_bond,  kernel, mu[3],   weights=w_bond,  sigma=s[3])
            r0_km      = self.kernel_mean(r0,      kernel, mu[4],   weights=w_bond,  sigma=s[4])
            polar_km   = self.kernel_mean(polar,   kernel, mu[5],   weights=w_bond,  sigma=s[5])
            k_ang_km   = self.kernel_mean(k_ang,   kernel, mu[6],   weights=w_angle, sigma=s[6])
            theta0_km  = self.kernel_mean(theta0,  kernel, mu[7],   weights=w_angle, sigma=s[7])
            k_dih_km   = self.kernel_mean(k_dih,   kernel, mu[8],   weights=w_dih,   sigma=s[8])
            desc = np.hstack([mass_km, charge_km, epsilon_km, sigma_km, k_bond_km, r0_km, polar_km, k_ang_km, theta0_km, k_dih_km])
        else:
            mass_km    = self.kernel_mean(mass,    kernel, mu_mass, weights=w_atom,  sigma=s_mass)
            charge_km  = self.kernel_mean(charge,  kernel, mu[0],   weights=w_atom,  sigma=s[0])
            epsilon_km = self.kernel_mean(epsilon, kernel, mu[1],   weights=w_atom,  sigma=s[1])
            sigma_km   = self.kernel_mean(sigma,   kernel, mu[2],   weights=w_atom,  sigma=s[2])
            k_bond_km  = self.kernel_mean(k_bond,  kernel, mu[3],   weights=w_bond,  sigma=s[3])
            r0_km      = self.kernel_mean(r0,      kernel, mu[4],   weights=w_bond,  sigma=s[4])
            k_ang_km   = self.kernel_mean(k_ang,   kernel, mu[5],   weights=w_angle, sigma=s[5])
            theta0_km  = self.kernel_mean(theta0,  kernel, mu[6],   weights=w_angle, sigma=s[6])
            k_dih_km   = self.kernel_mean(k_dih,   kernel, mu[7],   weights=w_dih,   sigma=s[7])
            desc = np.hstack([mass_km, charge_km, epsilon_km, sigma_km, k_bond_km, r0_km, k_ang_km, theta0_km, k_dih_km])

        return desc


    def ffkm_mp(self, smiles, ratio=None, mp=None, nk=None, kernel=None,
                s=None, s_mass=None, cyclic=10, mu=None, mu_mass=None, ignoreH=False):

        """Compute kernel-mean force-field descriptors for a batch of SMILES.

        Parameters
        ----------
        smiles : sequence or pandas.Series
            SMILES strings, or nested SMILES sequences for mixtures.
        ratio : array_like or None
            One composition vector per input entry. None selects the worker's
            default composition.
        mp : int or None
            Number of spawned workers. None uses the available CPU count.
            Default is ``None``.
        nk : int or None
            Number of evaluation centers per non-mass feature. None retains the
            configured count. Default is ``None``.
        kernel : callable or None
            Kernel evaluated at each scaled center. None uses Gaussian. Default
            is ``None``.
        s : float, list or None
            Bandwidth override for the non-mass features. Default is ``None``.
        s_mass : float or list or None
            Bandwidth override for mass. Default is ``None``.
        cyclic : int
            Repeat-unit count given to the cyclic oligomer builder. Default is
            ``10``.
        mu : sequence or None
            Centers for the non-mass features in scaled coordinates. Default is
            ``None``.
        mu_mass : array_like or None
            Centers for the mass feature in scaled coordinates. Default is
            ``None``.
        ignoreH : bool
            Exclude hydrogen-containing contributions when true. Default is
            ``False``.

        Returns
        -------
        pandas.DataFrame or iterator
            DataFrame with ``ffkm_desc_names`` columns if df was enabled.
            Otherwise, return the iterator from the worker pool.
        """
        if ratio is None:
            ratio = np.array([None]*len(smiles))
        if mp is None:
            mp = utils.cpu_count()

        c = utils.picklable_const()
        args = [[smi, ratio[i], nk, kernel, s, s_mass, mu, mu_mass, cyclic, ignoreH, self, c] for i, smi in enumerate(smiles)]
    
        with confu.ProcessPoolExecutor(max_workers=mp, mp_context=MP.get_context('spawn')) as executor:
            results = executor.map(ffkm_mp_wrapper, args)

        if self.df:
            if isinstance(smiles, pd.Series):
                desc_df = pd.DataFrame(results, columns=self.ffkm_desc_names(nk=nk), index=smiles.index)
            else:
                desc_df = pd.DataFrame(results, columns=self.ffkm_desc_names(nk=nk))
            return desc_df
        else:
            return results


    def ffkm_desc_names(self, nk=None):
        """Return kernel-mean feature names in concatenation order.

        Parameters
        ----------
        nk : int or None
            Number of non-mass centers used in the labels. None uses the
            configured count. Default is ``None``.

        Returns
        -------
        list of str
            Mass center names followed by indexed names for the remaining
            feature groups.
        """
        if nk is None:
            nk = self.nk

        if self.deuterium and self.si:
            desc_names = ['mass_H', 'mass_D', 'mass_C', 'mass_N', 'mass_O', 'mass_F', 'mass_Si', 'mass_P', 'mass_S', 'mass_Cl', 'mass_Br', 'mass_I']
        elif self.deuterium:
            desc_names = ['mass_H', 'mass_D', 'mass_C', 'mass_N', 'mass_O', 'mass_F', 'mass_P', 'mass_S', 'mass_Cl', 'mass_Br', 'mass_I']
        elif self.si:
            desc_names = ['mass_H', 'mass_C', 'mass_N', 'mass_O', 'mass_F', 'mass_Si', 'mass_P', 'mass_S', 'mass_Cl', 'mass_Br', 'mass_I']
        else:
            desc_names = ['mass_H', 'mass_C', 'mass_N', 'mass_O', 'mass_F', 'mass_P', 'mass_S', 'mass_Cl', 'mass_Br', 'mass_I']

        if self.polar:
            param_list = ['charge', 'epsilon', 'sigma', 'k_bond', 'r0', 'polar', 'k_angle', 'theta0', 'k_dih']
        else:
            param_list = ['charge', 'epsilon', 'sigma', 'k_bond', 'r0', 'k_angle', 'theta0', 'k_dih']

        for param in param_list:
            for i in range(nk):
                desc_names.append('%s_%i' % (param, i))

        return desc_names


    class min_max_scale():
        """Store the endpoints and scale used for affine feature scaling.

        Parameters
        ----------
        l : array_like
            Reference values from which the minimum and maximum are taken.
        vmax : float
            Upper output-range setting used when calculating the stored scale.
            Default is ``1.0``.
        vmin : float
            Offset applied to scaled values. Default is ``0.0``.

        Notes
        -----
        The stored scale multiplies the input range by (vmax − vmin). The
        default maps the reference endpoints to 0 and 1.
        """
        def __init__(self, l, vmax=1.0, vmin=0.0):
            """Initialize min_max_scale. See the class docstring for parameters."""
            l = np.array(l)
            l_max = np.max(l)
            l_min = np.min(l)
            self.s = (l_max - l_min) * (vmax - vmin)
            self.l_min = l_min
            self.l_max = l_max
            self.vmin = vmin
            self.vmax = vmax

        def scale(self, l):
            """Apply the stored affine scaling to input values.

            Parameters
            ----------
            l : array_like
                Values to scale.

            Returns
            -------
            numpy.ndarray
                Scaled values with the input shape.
            """
            return (np.array(l) - self.l_min) / self.s + self.vmin

        def unscale(self, l):
            """Reverse the stored affine scaling.

            Parameters
            ----------
            l : array_like
                Values in scaled coordinates.

            Returns
            -------
            numpy.ndarray
                Unscaled values with the input shape.
            """
            return (np.array(l) - self.vmin) * self.s + self.l_min


    def kernel_mean(self, vec, func, centers, weights=None, **kwargs):
        """Evaluate a kernel at every center and average over observations.

        Parameters
        ----------
        vec : numpy.ndarray
            Observations reshaped to one row.
        func : callable
            Kernel accepting broadcast observations and centers.
        centers : numpy.ndarray
            Evaluation centers reshaped to one column.
        weights : array_like or None
            Observation weights normalized by their sum. None uses the
            arithmetic mean. Default is ``None``.
        **kwargs : dict
            Options forwarded to func. For the built-in kernels, sigma selects
            the bandwidth.

        Returns
        -------
        numpy.ndarray
            One mean per center.
        """
        x = vec.reshape([1, -1])
        xm = centers.reshape([-1, 1])
        y = func(x, xm, **kwargs)
        if weights is None:
            km = np.mean(y, axis=1)
        else:
            weights = np.array(weights) / np.sum(weights)
            km = np.sum(y*weights, axis=1)
        return km


    def Gaussian(self, x, xm, **kwargs):
        """Evaluate an unnormalized Gaussian kernel.

        Parameters
        ----------
        x : float, int or numpy.ndarray
            Observation values supporting elementwise subtraction.
        xm : float, int or numpy.ndarray
            Center values with a shape broadcast-compatible with ``x``.
        **kwargs : dict
            Keyword ``sigma`` sets the bandwidth. Default is ``0.1``.

        Returns
        -------
        numpy.ndarray or numpy.generic
            Kernel values with the broadcast shape. Scalar inputs yield a NumPy
            scalar.

        Notes
        -----
        Convert sequences to NumPy arrays when passing a sequence for both
        arguments so the subtraction is elementwise.
        """
        sigma = kwargs.get('sigma', 0.1)
        return np.exp(-(x - xm)**2/(2*sigma**2))

    def Step(self, x, xm, **kwargs):
        """Evaluate a rectangular step kernel.

        Parameters
        ----------
        x : float, int or numpy.ndarray
            Observation values supporting elementwise subtraction.
        xm : float, int or numpy.ndarray
            Center values with a shape broadcast-compatible with ``x``.
        **kwargs : dict
            Keyword ``sigma`` sets the bandwidth. Default is ``0.1``.

        Returns
        -------
        numpy.ndarray
            Integer values with the broadcast shape. Each value is 1 when
            ``-sigma < x - xm <= sigma``, otherwise 0. Scalar inputs yield a
            zero-dimensional array.

        Notes
        -----
        Convert sequences to NumPy arrays when passing a sequence for both
        arguments so the subtraction is elementwise.
        """
        sigma = kwargs.get('sigma', 0.1)
        diff = x - xm
        return np.where((-sigma < diff) & (diff <= sigma), 1, 0)

    def Cauchy(self, x, xm, **kwargs):
        """Evaluate a Cauchy density kernel.

        Parameters
        ----------
        x : float, int or numpy.ndarray
            Observation values supporting elementwise subtraction.
        xm : float, int or numpy.ndarray
            Center values with a shape broadcast-compatible with ``x``.
        **kwargs : dict
            Keyword ``sigma`` sets the bandwidth. Default is ``0.1``.

        Returns
        -------
        numpy.ndarray, numpy.generic or float
            Kernel values with the broadcast shape. Python scalar inputs can
            yield a Python float.

        Notes
        -----
        Convert sequences to NumPy arrays when passing a sequence for both
        arguments so the subtraction is elementwise.
        """
        sigma = kwargs.get('sigma', 0.1)
        return sigma/(np.pi*((x-xm)**2 + sigma**2))

    def Laplace(self, x, xm, **kwargs):
        """Evaluate a Laplace density kernel.

        Parameters
        ----------
        x : float, int or numpy.ndarray
            Observation values supporting elementwise subtraction.
        xm : float, int or numpy.ndarray
            Center values with a shape broadcast-compatible with ``x``.
        **kwargs : dict
            Keyword ``sigma`` sets the bandwidth. Default is ``0.1``.

        Returns
        -------
        numpy.ndarray or numpy.generic
            Kernel values with the broadcast shape. Scalar inputs yield a NumPy
            scalar.

        Notes
        -----
        Convert sequences to NumPy arrays when passing a sequence for both
        arguments so the subtraction is elementwise.
        """
        sigma = kwargs.get('sigma', 0.1)
        return np.exp(-np.abs(x - xm)/sigma) / (2*sigma)


    def reverse_resolution_ffkm(self, desc_name, sigma=1):
        """Map a kernel descriptor label to the corresponding parameter interval.

        Parameters
        ----------
        desc_name : str
            Feature label from ``ffkm_desc_names``.
        sigma : float
            Bandwidth multiplier used in constructing the interval. Default is
            ``1``.

        Returns
        -------
        parameter : str
            Parameter family corresponding to the descriptor label.
        interval : tuple of float
            Lower and upper parameter values for the requested resolution.
        """
        if self.polar:
            desc_class = {'charge': 0, 'epsilon': 1, 'sigma': 2, 'k_bond': 3, 'r0': 4, 'polar': 5, 'k_angle': 6, 'theta0': 7, 'k_dih': 8}
        else:
            desc_class = {'charge': 0, 'epsilon': 1, 'sigma': 2, 'k_bond': 3, 'r0': 4, 'k_angle': 5, 'theta0': 6, 'k_dih': 7}

        f = '_'.join(desc_name.split('_')[0:-1])
        f_idx = desc_class[f]
        n = int(desc_name.split('_')[-1])

        atype = []
        if f == 'charge':
            l = self.charge_scale.unscale(self.mu[f_idx, n] - self.s[f_idx]*sigma)
            u = self.charge_scale.unscale(self.mu[f_idx, n] + self.s[f_idx]*sigma)

        elif f == 'epsilon':
            l = self.epsilon_scale.unscale(self.mu[f_idx, n] - self.s[f_idx]*sigma)
            u = self.epsilon_scale.unscale(self.mu[f_idx, n] + self.s[f_idx]*sigma)
            for key, val in self.ff.param.pt.items():
                if l <= val.epsilon <= u:
                    atype.append(key)

        elif f == 'sigma':
            l = self.sigma_scale.unscale(self.mu[f_idx, n] - self.s[f_idx]*sigma)
            u = self.sigma_scale.unscale(self.mu[f_idx, n] + self.s[f_idx]*sigma)
            for key, val in self.ff.param.pt.items():
                if l <= val.sigma <= u:
                    atype.append(key)

        elif f == 'k_bond':
            l = self.k_bond_scale.unscale(self.mu[f_idx, n] - self.s[f_idx]*sigma)
            u = self.k_bond_scale.unscale(self.mu[f_idx, n] + self.s[f_idx]*sigma)
            for key, val in self.ff.param.bt.items():
                if l <= val.k <= u:
                    atype.append(key)

        elif f == 'r0':
            l = self.r0_scale.unscale(self.mu[f_idx, n] - self.s[f_idx]*sigma)
            u = self.r0_scale.unscale(self.mu[f_idx, n] + self.s[f_idx]*sigma)
            for key, val in self.ff.param.bt.items():
                if l <= val.r0 <= u:
                    atype.append(key)

        elif f == 'polar':
            l = self.polar_scale.unscale(self.mu[f_idx, n] - self.s[f_idx]*sigma)
            u = self.polar_scale.unscale(self.mu[f_idx, n] + self.s[f_idx]*sigma)

        elif f == 'k_angle':
            l = self.k_ang_scale.unscale(self.mu[f_idx, n] - self.s[f_idx]*sigma)
            u = self.k_ang_scale.unscale(self.mu[f_idx, n] + self.s[f_idx]*sigma)
            for key, val in self.ff.param.at.items():
                if l <= val.k <= u:
                    atype.append(key)

        elif f == 'theta0':
            l = self.theta0_scale.unscale(self.mu[f_idx, n] - self.s[f_idx]*sigma)
            u = self.theta0_scale.unscale(self.mu[f_idx, n] + self.s[f_idx]*sigma)
            for key, val in self.ff.param.at.items():
                if l <= val.theta0 <= u:
                    atype.append(key)

        elif f == 'k_dih':
            l = self.k_dih_scale.unscale(self.mu[f_idx, n] - self.s[f_idx]*sigma)
            u = self.k_dih_scale.unscale(self.mu[f_idx, n] + self.s[f_idx]*sigma)
            for key, val in self.ff.param.dt.items():
                if l <= np.max(val.k) <= u:
                    atype.append(key)

        return atype, (l, u)


    def mic(self, desc, y, mp=None):
        """Compute the maximal information coefficient of every feature against a
        target.

        Parameters
        ----------
        desc : pandas.DataFrame, numpy.ndarray or list
            Samples by feature matrix.
        y : array_like
            Target values in sample order.
        mp : int or None
            Number of worker processes. Default is ``None``.

        Returns
        -------
        pandas.Series
            One score per column, indexed by DataFrame column names when
            supplied.

        Notes
        -----
        Requires optional minepy. An unavailable minepy is reported through
        ``core.utils.radon_print`` at error level.
        """
        if not mic_avail:
            utils.radon_print('Cannot import minepy. You can use mic_ffkm by "pip install minepy"', level=3)
            return dict()

        if mp is None:
            mp = utils.cpu_count()

        idx = None
        if isinstance(desc, pd.DataFrame):
            idx = desc.columns
            val = desc.values
        elif isinstance(desc, list) or isinstance(desc, np.ndarray):
            val = np.array(desc)

        args = [[np.array(d), np.array(y)] for d in val.T]
        with confu.ProcessPoolExecutor(max_workers=mp, mp_context=MP.get_context('spawn')) as executor:
            results = executor.map(mic_mp_wrapper, args)

        mic_seri = pd.Series(results, index=idx)

        return mic_seri


    def mic_ffkm_visualize(self, mic_seri, file_name='MIC.png', plt_show=False):
        """Plot featurewise MIC scores for kernel-mean descriptors.

        Parameters
        ----------
        mic_seri : pandas.Series or array_like
            Scores in the order of the descriptor names.
        file_name : str
            Path for the rendered figure. Default is ``'MIC.png'``.
        plt_show : bool
            Display the figure when true. Default is ``False``.

        Notes
        -----
        Writes the plot to disk and closes the figure when interactive display
        is disabled.
        """
        num_i = 0
        num_l = 0
        fig, ax = plt.subplots(figsize=(16, 6))

        if isinstance(mic_seri, pd.Series):
            mic_val = mic_seri.values
        elif isinstance(mic_seri, dict):
            mic_val = mic_seri.values()
        elif isinstance(mic_seri, list) or isinstance(mic_seri, np.array):
            mic_val = np.array(mic_seri)

        num_l += len(self.ff_mass)
        plt.bar(range(num_l), mic_val[num_i:num_l], align="center", width=0.5)

        if self.polar:
            n = 9
            x_tics = [(num_l-1)/2, *[num_l+self.nk*x+((self.nk-1)/2) for x in range(n)]]
            x_tics_label = ['mass', 'charge', r'$\epsilon$', r'$\sigma$', r'$K_{bond}$', r'$r_{0}$', 'polar',
                           r'$K_{angle}$', r'$\theta_{0}$', r'$K_{dihedral}$']
        else:
            n = 8
            x_tics = [(num_l-1)/2, *[num_l+self.nk*x+((self.nk-1)/2) for x in range(n)]]
            x_tics_label = ['mass', 'charge', r'$\epsilon$', r'$\sigma$', r'$K_{bond}$', r'$r_{0}$',
                           r'$K_{angle}$', r'$\theta_{0}$', r'$K_{dihedral}$']

        for i in range(n):
            num_i = num_l
            num_l += self.nk
            plt.bar(range(num_i, num_l), mic_val[num_i:num_l], align="center", width=0.5)

        ax.set_ylabel('MIC', fontsize=14)
        ax.tick_params(axis='y', labelsize=12)
        ax.set_xticks(x_tics) 
        ax.set_xticklabels(x_tics_label)
        ax.tick_params(axis='x', labelsize=12)

        if plt_show:
            plt.show()

        if file_name is not None:
            if isinstance(file_name, list):
                for f in file_name:
                    fig.savefig(f, dpi=500, bbox_inches="tight")
            else:
                fig.savefig(file_name, dpi=500, bbox_inches="tight")

        plt.close(fig)


    def mic_ffss_visualize(self, mic_seri, file_name='MIC.png', plt_show=False):
        """Plot featurewise MIC scores for summary-statistic descriptors.

        Parameters
        ----------
        mic_seri : pandas.Series or array_like
            Scores in the order of the descriptor names.
        file_name : str
            Path for the rendered figure. Default is ``'MIC.png'``.
        plt_show : bool
            Display the figure when true. Default is ``False``.

        Notes
        -----
        Writes the plot to disk and closes the figure when interactive display
        is disabled.
        """
        num_i = 0
        num_l = len(self.stats)
        fig, ax = plt.subplots(figsize=(16, 6))

        if isinstance(mic_seri, pd.Series):
            mic_val = mic_seri.values
        elif isinstance(mic_seri, dict):
            mic_val = mic_seri.values()
        elif isinstance(mic_seri, list) or isinstance(mic_seri, np.array):
            mic_val = np.array(mic_seri)

        if self.polar:
            x_tics_label = ['mass', 'charge', r'$\epsilon$', r'$\sigma$', r'$K_{bond}$', r'$r_{0}$', 'polar',
                           r'$K_{angle}$', r'$\theta_{0}$', r'$K_{dihedral}$']
        else:
            x_tics_label = ['mass', 'charge', r'$\epsilon$', r'$\sigma$', r'$K_{bond}$', r'$r_{0}$',
                           r'$K_{angle}$', r'$\theta_{0}$', r'$K_{dihedral}$']
        x_tics = [len(self.stats)*x+((len(self.stats)-1)/2) for x in range(len(x_tics_label))]

        for i in range(len(x_tics_label)):
            plt.bar(range(num_i, num_l), mic_val[num_i:num_l], align="center", width=0.5)
            num_i = num_l
            num_l += len(self.stats)

        ax.set_ylabel('MIC', fontsize=14)
        ax.tick_params(axis='y', labelsize=12)
        ax.set_xticks(x_tics) 
        ax.set_xticklabels(x_tics_label)
        ax.tick_params(axis='x', labelsize=12)

        if plt_show:
            plt.show()

        if file_name is not None:
            if isinstance(file_name, list):
                for f in file_name:
                    fig.savefig(f, dpi=500, bbox_inches="tight")
            else:
                fig.savefig(file_name, dpi=500, bbox_inches="tight")

        plt.close(fig)


def ffss_mp_wrapper(args):
    """Calculate summary descriptors for one worker task.

    Parameters
    ----------
    args : tuple
        Packed inputs in order: ``smi``, ``ratio``, ``cyclic``, ``ignoreH``,
        ``descobj``, ``c``.

    Returns
    -------
    numpy.ndarray
        Summary statistics or a sentinel descriptor on the handled failure
        path.
    """
    flag = True
    mols = []

    smi, ratio, cyclic, ignoreH, descobj, c = args
    utils.restore_const(c)

    if type(smi) is not list:
        smi = [smi]

    try:
        for smiles in smi:
            if cyclic > 0 and smiles.count('*') == 2:
                mol = poly.make_cyclicpolymer(smiles, n=cyclic, return_mol=True, removeHs=False)
            else:
                mol = Chem.MolFromSmiles(smiles)
                mol = Chem.AddHs(mol)
            result = descobj.ff.ff_assign(mol, charge='gasteiger')
            mols.append(mol)
            if not result:
                flag = False

        if flag:
            desc = descobj.ff_summary_statistics(mols, ratio=ratio, ignoreH=ignoreH)
        else:
            utils.radon_print('Fail to assign force field. %s' % (str(','.join(smi))), level=2)
            desc = np.full(len(descobj.ffss_desc_names()), np.nan)
    except Exception as e:
        is_str = np.array([isinstance(s, str) for s in smi])
        if np.all(is_str):
            utils.radon_print('Fail to calculate descriptor. %s %s' % (str(','.join(smi)), str(e)), level=2)
        else:
            utils.radon_print('Fail to calculate descriptor because input SMILES includes illegal data.')
        desc = np.full(len(descobj.ffss_desc_names()), np.nan)

    return desc


def ffkm_mp_wrapper(args):
    """Calculate kernel-mean descriptors for one worker task.

    Parameters
    ----------
    args : tuple
        Packed inputs in order: ``smi``, ``ratio``, ``nk``, ``kernel``, ``s``,
        ``s_mass``, ``mu``, ``mu_mass``, ``cyclic``, ``ignoreH``, ``descobj``,
        ``c``.

    Returns
    -------
    numpy.ndarray
        Kernel-mean feature vector or a sentinel descriptor on the handled
        failure path.
    """
    flag = True
    mols = []

    smi, ratio, nk, kernel, s, s_mass, mu, mu_mass, cyclic, ignoreH, descobj, c = args
    utils.restore_const(c)

    if type(smi) is not list:
        smi = [smi]

    try:
        for smiles in smi:
            if cyclic > 0 and smiles.count('*') == 2:
                mol = poly.make_cyclicpolymer(smiles, n=cyclic, return_mol=True, removeHs=False)
            else:
                mol = Chem.MolFromSmiles(smiles)
                mol = Chem.AddHs(mol)
            result = descobj.ff.ff_assign(mol, charge='gasteiger')
            mols.append(mol)
            if not result:
                flag = False

        if flag:
            desc = descobj.ff_kernel_mean(mols, ratio=ratio, nk=nk, kernel=kernel,
                                          s=s, s_mass=s_mass, mu=mu, mu_mass=mu_mass, ignoreH=ignoreH)
        else:
            utils.radon_print('Fail to assign force field. %s' % (str(','.join(smi))), level=2)
            desc = np.full(len(descobj.ffkm_desc_names(nk=nk)), np.nan)

    except Exception as e:
        is_str = np.array([isinstance(s, str) for s in smi])
        if np.all(is_str):
            utils.radon_print('Fail to calculate descriptor. %s %s' % (str(','.join(smi)), str(e)), level=2)
        else:
            utils.radon_print('Fail to calculate descriptor because input SMILES includes illegal data.')
        desc = np.full(len(descobj.ffkm_desc_names(nk=nk)), np.nan)

    return desc


def get_param_mp_wrapper(args):
    """Extract and scale force-field parameters for one worker task.

    Parameters
    ----------
    args : sequence
        Packed inputs in order: ``smi``, ``cyclic``,
        ``ignoreH``, ``descobj``, and ``c``.

    Returns
    -------
    list of list of float
        Min-max-scaled parameter sequences for each configured
        feature channel. Returns a single NaN per channel
        if molecule preparation or force-field assignment fails.

    Notes
    -----
    Restores RadonPy settings in the worker process.
    Hydrogen-containing contributions are excluded when
    ``ignoreH`` is true.
    """
    smi, cyclic, ignoreH, descobj, c = args
    utils.restore_const(c)

    try:
        if cyclic > 0 and smi.count('*') == 2:
            mol = poly.make_cyclicpolymer(smi, n=cyclic, return_mol=True, removeHs=False)
        else:
            mol = Chem.MolFromSmiles(smi)
            mol = Chem.AddHs(mol)
        result = descobj.ff.ff_assign(mol, charge='gasteiger')
    except:
        result = False

    mass = charge = epsilon = sigma = k_bond = r0 = polar = k_ang = theta0 = k_dih = np.array([np.nan])
    if result:
        if descobj.polar:
            mass, charge, epsilon, sigma, k_bond, r0, polar, k_ang, theta0, k_dih = descobj.get_param_list(mol, ignoreH=ignoreH)
        else:
            mass, charge, epsilon, sigma, k_bond, r0, k_ang, theta0, k_dih = descobj.get_param_list(mol, ignoreH=ignoreH)
        
        mass    = descobj.mass_scale.scale(mass)
        charge  = descobj.charge_scale.scale(charge)
        epsilon = descobj.epsilon_scale.scale(epsilon)
        sigma   = descobj.sigma_scale.scale(sigma)
        k_bond  = descobj.k_bond_scale.scale(k_bond)
        r0      = descobj.r0_scale.scale(r0)
        if descobj.polar:
            polar = descobj.polar_scale.scale(polar)
        k_ang   = descobj.k_ang_scale.scale(k_ang)
        theta0  = descobj.theta0_scale.scale(theta0)
        k_dih   = descobj.k_dih_scale.scale(k_dih)

        if descobj.polar:
            param = [mass.tolist(), charge.tolist(), epsilon.tolist(), sigma.tolist(),
                     k_bond.tolist(), r0.tolist(), polar.tolist(), k_ang.tolist(), theta0.tolist(), k_dih.tolist()]
        else:
            param = [mass.tolist(), charge.tolist(), epsilon.tolist(), sigma.tolist(),
                     k_bond.tolist(), r0.tolist(), k_ang.tolist(), theta0.tolist(), k_dih.tolist()]

    else:
        utils.radon_print('Fail to assign force field. %s' % str(smi), level=2)
        if descobj.polar:
            param = np.full((10, 1), np.nan).tolist()
        else:
            param = np.full((9, 1), np.nan).tolist()

    return param


def mic_mp_wrapper(args):
    """Calculate one maximal information coefficient.

    Parameters
    ----------
    args : tuple
        Packed inputs in order: ``x``, ``y``.

    Returns
    -------
    float
        MIC score for the supplied descriptor and target values.
    """
    x, y = args
    mine = MINE()
    mine.compute_score(x, y)
    return mine.mic()

