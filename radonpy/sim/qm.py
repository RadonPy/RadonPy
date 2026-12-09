#  Copyright (c) 2026. RadonPy developers. All rights reserved.
#  Use of this source code is governed by a BSD-3-style
#  license that can be found in the LICENSE file.

# ******************************************************************************
# sim.qm module
# ******************************************************************************

"""Run quantum property, charge, optimization, and conformer workflows."""
import numpy as np
import os
import json
import gc
from rdkit import Chem
from rdkit import Geometry as Geom
from ..core import utils, const, calc
from .qm_wrapper import QMw

__version__ = '1.0b2'


def assign_charges(mol, charge='RESP', confId=0, opt=True, work_dir=None, tmp_dir=None, log_name='charge', qm_solver='psi4',
    opt_method='wb97m-d3bj', opt_basis='6-31G(d,p)', geom_iter=50, geom_conv='QCHEM', geom_algorithm='RFO',
    charge_method='HF', charge_basis='6-31G(d)', charge_basis_gen={'Br':'6-31G(d)', 'I': 'lanl2dz'},
    total_charge=None, total_multiplicity=None, **kwargs):
    """Assign atomic charges using the selected charge model.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    charge : str
        Select charge type of gasteiger, RESP, ESP, Mulliken, Lowdin, or zero.
        Default is ``'RESP'``.
    confId : int
        RDKit conformer ID passed to the charge calculation. Default is ``0``.
    opt : bool
        Do optimization. Default is ``True``.
    work_dir : str or None
        Work directory path. Default is ``None``.
    tmp_dir : str or None
        Directory for temporary files. Default is ``None``.
    log_name : str
        Base name used for solver log output. Default is ``'charge'``.
    qm_solver : str
        Quantum chemistry backend selector passed to QMw. Default is
        ``'psi4'``.
    opt_method : str
        Using method in the optimize calculation.
        Default is ``'wb97m-d3bj'``.
    opt_basis : str
        Using basis set in the optimize calculation.
        Default is ``'6-31G(d,p)'``.
    geom_iter : int
        Maximum geometry optimization iterations. Default is ``50``.
    geom_conv : str
        Geometry convergence criterion passed to the wrapper. Default is
        ``'QCHEM'``.
    geom_algorithm : str
        Optimization step algorithm passed to the quantum chemistry wrapper.
        Default is ``'RFO'``.
    charge_method : str
        Using method in the charge calculation.
        Default is ``'HF'``.
    charge_basis : str
        Using basis set in the charge calculation.
        Default is ``'6-31G(d)'``.
    charge_basis_gen : dict
        Using basis set in the charge calculation for each element. Default is
        ``{'Br': '6-31G(d)', 'I': 'lanl2dz'}``.
    total_charge : int or None
        Total charge in elementary charges, if specified. Default is ``None``.
    total_multiplicity : int or None
        Spin multiplicity override. Default is ``None``.
    **kwargs : dict
        Forwarded to ``calc.assign_charges``.

    Returns
    -------
    bool
        Charge assignment status returned by core.calc.assign_charges.

    Notes
    -----
    For model-specific behavior and solver options, see
    ``core.calc.assign_charges``.
    """
    flag = calc.assign_charges(mol, charge=charge, confId=confId, opt=opt, work_dir=work_dir, tmp_dir=tmp_dir, log_name=log_name, qm_solver=qm_solver,
            opt_method=opt_method, opt_basis=opt_basis, geom_iter=geom_iter, geom_conv=geom_conv, geom_algorithm=geom_algorithm,
            charge_method=charge_method, charge_basis=charge_basis, charge_basis_gen=charge_basis_gen,
            total_charge=total_charge, total_multiplicity=total_multiplicity, **kwargs)

    return flag
        

def conformation_search(mol, ff=None, nconf=1000, dft_nconf=4, etkdg_ver=2, rmsthresh=0.5, tfdthresh=0.02, clustering='TFD', qm_solver='psi4',
    opt_method='wb97m-d3bj', opt_basis='6-31G(d,p)', opt_basis_gen={'Br': '6-31G(d,p)', 'I': 'lanl2dz'},
    geom_iter=50, geom_conv='QCHEM', geom_algorithm='RFO', log_name='mol', solver='lammps', solver_path=None, work_dir=None, tmp_dir=None,
    etkdg_omp=-1, psi4_omp=-1, psi4_mp=0, omp=1, mpi=-1, gpu=0, mm_mp=0, memory=1000, total_charge=None, total_multiplicity=None, **kwargs):
    """Run the conformer search and optional QM ranking.

    Conformation search
    This is wrapper function of core.calc.conformation_search

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Molecule on which to operate.
    ff : object
        Force field instance. If None, MMFF94 optimization is carried out by
        RDKit. Default is ``None``.
    nconf : int
        Number of generating conformations. Default is ``1000``.
    dft_nconf : int
        Number of conformations for DFT optimization.
        Default is ``4``.
    etkdg_ver : int
        RDKit ETKDG embedding version selector. Default is ``2``.
    rmsthresh : float
        RMSD threshold in angstroms for RMSD-based conformer clustering.
        Default is ``0.5``.
    tfdthresh : float
        Torsion-fingerprint dissimilarity threshold for TFD clustering. Default
        is ``0.02``.
    clustering : str
        Conformer clustering criterion, such as TFD or RMSD. Default is
        ``'TFD'``.
    qm_solver : str
        Quantum chemistry backend selector passed to QMw. Default is
        ``'psi4'``.
    opt_method : str
        Using method in the optimize calculation.
        Default is ``'wb97m-d3bj'``.
    opt_basis : str
        Using basis set in the optimize calculation.
        Default is ``'6-31G(d,p)'``.
    opt_basis_gen : dict
        Using basis set in the optimize calculation for each element. Default
        is ``{'Br': '6-31G(d,p)', 'I': 'lanl2dz'}``.
    geom_iter : int
        Maximum geometry optimization iterations. Default is ``50``.
    geom_conv : str
        Geometry convergence criterion passed to the wrapper. Default is
        ``'QCHEM'``.
    geom_algorithm : str
        Optimization step algorithm passed to the quantum chemistry wrapper.
        Default is ``'RFO'``.
    log_name : str
        Base name used for solver log output. Default is ``'mol'``.
    solver : str
        Lammps. Default is ``'lammps'``.
    solver_path : str or None
        File path of solver. Default is ``None``.
    work_dir : str or None
        Path of work directory. Default is ``None``.
    tmp_dir : str or None
        Directory for temporary files. Default is ``None``.
    etkdg_omp : int
        Number of threads of OpenMP in ETKDG of RDkit. Default is ``-1``.
    psi4_omp : int
        Number of threads of OpenMP in Psi4. Default is ``-1``.
    psi4_mp : int
        Number of parallel execution of Psi4 in DFT optimization. Default is
        ``0``.
    omp : int
        Number of threads of OpenMP in LAMMPS. Default is ``1``.
    mpi : int
        Number of MPI process in LAMMPS. Default is ``-1``.
    gpu : int
        Number of GPU in LAMMPS. Default is ``0``.
    mm_mp : int
        Number of parallel execution of LAMMPS or RDKit in MM optimization.
        Default is ``0``.
    memory : int
        Memory limit in megabytes for the solver run. Default is ``1000``.
    total_charge : int or None
        Total charge in elementary charges, if specified. Default is ``None``.
    total_multiplicity : int or None
        Spin multiplicity override. Default is ``None``.
    **kwargs : dict
        Forwarded to ``calc.conformation_search``.

    Returns
    -------
    mol : rdkit.Chem.Mol
        Molecule containing retained conformers.
    energy : numpy.ndarray
        Energies returned by the conformer search.
    """
    mol, energy = calc.conformation_search(mol, ff=ff, nconf=nconf, dft_nconf=dft_nconf, etkdg_ver=etkdg_ver, rmsthresh=rmsthresh, qm_solver=qm_solver,
                tfdthresh=tfdthresh, clustering=clustering, opt_method=opt_method, opt_basis=opt_basis,
                opt_basis_gen=opt_basis_gen, geom_iter=geom_iter, geom_conv=geom_conv, geom_algorithm=geom_algorithm, log_name=log_name,
                solver=solver, solver_path=solver_path, work_dir=work_dir, tmp_dir=tmp_dir,
                etkdg_omp=etkdg_omp, psi4_omp=psi4_omp, psi4_mp=psi4_mp, omp=omp, mpi=mpi, gpu=gpu, mm_mp=mm_mp, memory=memory,
                total_charge=total_charge, total_multiplicity=total_multiplicity, **kwargs)

    return mol, energy


def sp_prop(mol, confId=0, opt=True, work_dir=None, tmp_dir=None, log_name='sp_prop', qm_solver='psi4',
    opt_method='wb97m-d3bj', opt_basis='6-31G(d,p)', opt_basis_gen={'Br': '6-31G(d,p)', 'I': 'lanl2dz'}, 
    geom_iter=50, geom_conv='QCHEM', geom_algorithm='RFO',
    sp_method='wb97m-d3bj', sp_basis='6-311G(d,p)', sp_basis_gen={'Br': '6-311G(d,p)', 'I': 'lanl2dz'},
    total_charge=None, total_multiplicity=None, **kwargs):
    """Calculate quantum single-point energy, frontier orbital energies, and
    dipole moment.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Input molecule with the conformer selected by ``confId``.
    confId : int
        RDKit conformer ID. Default is ``0``.
    opt : bool
        Optimize the selected conformer before calculating the property and
        write the resulting coordinates to the input molecule. Default is
        ``True``.
    work_dir : str or None
        Work directory path. Default is ``None``.
    tmp_dir : str or None
        Directory for temporary files. Default is ``None``.
    log_name : str
        Base name used for solver log output. Default is ``'sp_prop'``.
    qm_solver : str
        Quantum chemistry backend selector passed to QMw. Default is
        ``'psi4'``.
    opt_method : str
        Using method in the optimize calculation.
        Default is ``'wb97m-d3bj'``.
    opt_basis : str
        Using basis set in the optimize calculation.
        Default is ``'6-31G(d,p)'``.
    opt_basis_gen : dict
        Per-element basis overrides for optimization. Default is
        ``{'Br': '6-31G(d,p)', 'I': 'lanl2dz'}``.
    geom_iter : int
        Maximum geometry optimization iterations. Default is ``50``.
    geom_conv : str
        Geometry convergence criterion passed to the wrapper. Default is
        ``'QCHEM'``.
    geom_algorithm : str
        Optimization step algorithm passed to the quantum chemistry wrapper.
        Default is ``'RFO'``.
    sp_method : str
        Using method in the single point calculation.
        Default is ``'wb97m-d3bj'``.
    sp_basis : str
        Basis set for the single-point calculation. Default is ``'6-311G(d,p)'``.
    sp_basis_gen : dict
        Per-element basis overrides for single-point calculations. Default is
        ``{'Br': '6-311G(d,p)', 'I': 'lanl2dz'}``.
    total_charge : int or None
        Total charge in elementary charges, if specified. Default is ``None``.
    total_multiplicity : int or None
        Spin multiplicity override. Default is ``None``.
    **kwargs : dict
        Forwarded to ``QMw``.

    Returns
    -------
    dict
        ``qm_total_energy`` in kJ/mol, ``qm_homo`` and ``qm_lumo`` in eV, and
        ``qm_dipole`` and its Cartesian components in debye. Returns an empty
        dictionary if the optimization reports an error.

    Notes
    -----
    Requires a QM backend that implements the requested calculation. The
    backend can write log and scratch files.
    """
    e_prop = {}
    
    if type(total_charge) is int:
        kwargs['charge'] = total_charge
    if type(total_multiplicity) is int:
        kwargs['multiplicity'] = total_multiplicity

    psi4mol = QMw(mol, confId=confId, work_dir=work_dir, tmp_dir=tmp_dir, method=opt_method, basis=opt_basis, basis_gen=opt_basis_gen, qm_solver=qm_solver,
                    name=log_name, **kwargs)
    if opt:
        psi4mol.optimize(geom_iter=geom_iter, geom_conv=geom_conv, geom_algorithm=geom_algorithm)
        if psi4mol.error_flag:
            utils.radon_print('Psi4 optimization error in sim.qm.sp_prop.', level=2)
            return e_prop

        coord = psi4mol.mol.GetConformer(confId).GetPositions()
        for i, atom in enumerate(psi4mol.mol.GetAtoms()):
            mol.GetConformer(confId).SetAtomPosition(i, Geom.Point3D(coord[i, 0], coord[i, 1], coord[i, 2]))

    psi4mol.method = sp_method
    psi4mol.basis = sp_basis
    psi4mol.basis_gen = sp_basis_gen

    e_prop['qm_total_energy'] = psi4mol.energy()
    e_prop['qm_homo'] = psi4mol.homo
    e_prop['qm_lumo'] = psi4mol.lumo
    e_prop['qm_dipole_x'], e_prop['qm_dipole_y'], e_prop['qm_dipole_z'] = psi4mol.dipole
    e_prop['qm_dipole'] = np.sqrt(e_prop['qm_dipole_x']**2 + e_prop['qm_dipole_y']**2 + e_prop['qm_dipole_z']**2)

    del psi4mol
    gc.collect()

    return e_prop


def polarizability(mol, confId=0, opt=True, work_dir=None, tmp_dir=None, log_name='polarizability', qm_solver='psi4', mp=0,
    opt_method='wb97m-d3bj', opt_basis='6-31G(d,p)', opt_basis_gen={'Br': '6-31G(d,p)', 'I': 'lanl2dz'}, 
    geom_iter=50, geom_conv='QCHEM', geom_algorithm='RFO',
    polar_method='wb97m-d3bj', polar_basis='6-311+G(2d,p)', polar_basis_gen={'Br': '6-311G(d,p)', 'I': 'lanl2dz'},
    total_charge=None, total_multiplicity=None, **kwargs):
    """Calculate a molecular polarizability and its tensor components.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Input molecule with the conformer selected by ``confId``.
    confId : int
        RDKit conformer ID. Default is ``0``.
    opt : bool
        Optimize the selected conformer before calculating the property and
        write the resulting coordinates to the input molecule. Default is
        ``True``.
    work_dir : str or None
        Work directory path. Default is ``None``.
    tmp_dir : str or None
        Directory for temporary files. Default is ``None``.
    log_name : str
        Base name used for solver log output. Default is ``'polarizability'``.
    qm_solver : str
        Quantum chemistry backend selector passed to QMw. Default is
        ``'psi4'``.
    mp : int or None
        Number of worker processes. Default is ``0``.
    opt_method : str
        Using method in the optimize calculation.
        Default is ``'wb97m-d3bj'``.
    opt_basis : str
        Using basis set in the optimize calculation.
        Default is ``'6-31G(d,p)'``.
    opt_basis_gen : dict
        Using basis set in the optimize calculation for each element. Default
        is ``{'Br': '6-31G(d,p)', 'I': 'lanl2dz'}``.
    geom_iter : int
        Maximum geometry optimization iterations. Default is ``50``.
    geom_conv : str
        Geometry convergence criterion passed to the wrapper. Default is
        ``'QCHEM'``.
    geom_algorithm : str
        Optimization step algorithm passed to the quantum chemistry wrapper.
        Default is ``'RFO'``.
    polar_method : str
        Using method in the polarizability calculation.
        Default is ``'wb97m-d3bj'``.
    polar_basis : str
        Using basis set in the polarizability calculation.
        Default is ``'6-311+G(2d,p)'``.
    polar_basis_gen : dict
        Per-element basis overrides. Default is ``{'Br': '6-311G(d,p)',
        'I': 'lanl2dz'}``.
    total_charge : int or None
        Total charge in elementary charges, if specified. Default is ``None``.
    total_multiplicity : int or None
        Spin multiplicity override. Default is ``None``.
    **kwargs : dict
        Forwarded to ``QMw``.

    Returns
    -------
    dict
        ``qm_polarizability`` and tensor component fields with suffixes
        ``_xx``, ``_yy``, ``_zz``, ``_xy``, ``_xz``, and ``_yz`` in Å³.
        Returns an empty dictionary if the optimization reports an error.

    Notes
    -----
    Requires a QM backend that implements the requested calculation. The
    backend can write log and scratch files.
    """
    polar_data = {}

    if type(total_charge) is int:
        kwargs['charge'] = total_charge
    if type(total_multiplicity) is int:
        kwargs['multiplicity'] = total_multiplicity

    psi4mol = QMw(mol, confId=confId, work_dir=work_dir, tmp_dir=tmp_dir, method=opt_method, basis=opt_basis, basis_gen=opt_basis_gen, qm_solver=qm_solver,
                    name=log_name, **kwargs)
    if opt:
        psi4mol.optimize(geom_iter=geom_iter, geom_conv=geom_conv, geom_algorithm=geom_algorithm)
        if psi4mol.error_flag:
            utils.radon_print('Psi4 optimization error in calc.polarizability.', level=2)
            return polar_data

        coord = psi4mol.mol.GetConformer(confId).GetPositions()
        for i, atom in enumerate(psi4mol.mol.GetAtoms()):
            mol.GetConformer(confId).SetAtomPosition(i, Geom.Point3D(coord[i, 0], coord[i, 1], coord[i, 2]))

    psi4mol.method = polar_method
    psi4mol.basis = polar_basis
    psi4mol.basis_gen = polar_basis_gen

    alpha, d_mu = psi4mol.polar(mp=mp)
    if psi4mol.error_flag:
        utils.radon_print('Psi4 polarizability calculation error in sim.qm.polarizability.', level=2)

    polar_data = {
        'qm_polarizability': alpha,
        'qm_polarizability_xx': d_mu[0, 0],
        'qm_polarizability_yy': d_mu[1, 1],
        'qm_polarizability_zz': d_mu[2, 2],
        'qm_polarizability_xy': (d_mu[0, 1]+d_mu[1, 0])/2,
        'qm_polarizability_xz': (d_mu[0, 2]+d_mu[2, 0])/2,
        'qm_polarizability_yz': (d_mu[1, 2]+d_mu[2, 1])/2,
    }

    del psi4mol
    gc.collect()

    return polar_data


def refractive_index(mols, density, ratio=None, confId=0, opt=True, work_dir=None, tmp_dir=None, log_name='refractive_index', qm_solver='psi4', mp=0,
        opt_method='wb97m-d3bj', opt_basis='6-31G(d,p)', opt_basis_gen={'Br': '6-31G(d,p)', 'I': 'lanl2dz'}, 
        geom_iter=50, geom_conv='QCHEM', geom_algorithm='RFO',
        polar_method='wb97m-d3bj', polar_basis='6-311+G(2d,p)', polar_basis_gen={'Br': '6-311G(d,p)', 'I': 'lanl2dz'},
        total_charge=None, total_multiplicity=None, **kwargs):
    """Estimate refractive index from QM polarizabilities for the input
    composition.

    Parameters
    ----------
    mols : rdkit.Chem.Mol or iterable of rdkit.Chem.Mol
        One molecule or a reusable collection in composition order. Each
        molecule must have the conformer selected by ``confId``.
    density : float
        Bulk mass density in g/cm³.
    ratio : list, numpy.ndarray or None
        Composition weights in molecule order, passed to
        ``core.calc.refractive_index``. Default is ``None`` for equal weights.
    confId : int
        RDKit conformer ID. Default is ``0``.
    opt : bool
        Optimize each selected conformer before calculating the property and
        write the resulting coordinates to its input molecule. Default is
        ``True``.
    work_dir : str or None
        Work directory path. Default is ``None``.
    tmp_dir : str or None
        Directory for temporary files. Default is ``None``.
    log_name : str
        Base name used for solver log output. Default is
        ``'refractive_index'``.
    qm_solver : str
        Quantum chemistry backend selector passed to QMw. Default is
        ``'psi4'``.
    mp : int or None
        Number of worker processes. Default is ``0``.
    opt_method : str
        Using method in the optimize calculation.
        Default is ``'wb97m-d3bj'``.
    opt_basis : str
        Using basis set in the optimize calculation.
        Default is ``'6-31G(d,p)'``.
    opt_basis_gen : dict
        Using basis set in the optimize calculation for each element. Default
        is ``{'Br': '6-31G(d,p)', 'I': 'lanl2dz'}``.
    geom_iter : int
        Maximum geometry optimization iterations. Default is ``50``.
    geom_conv : str
        Geometry convergence criterion passed to the wrapper. Default is
        ``'QCHEM'``.
    geom_algorithm : str
        Optimization step algorithm passed to the quantum chemistry wrapper.
        Default is ``'RFO'``.
    polar_method : str
        Using method in the polarizability calculation.
        Default is ``'wb97m-d3bj'``.
    polar_basis : str
        Using basis set in the polarizability calculation.
        Default is ``'6-311+G(2d,p)'``.
    polar_basis_gen : dict
        Per-element basis overrides. Default is ``{'Br': '6-311G(d,p)',
        'I': 'lanl2dz'}``.
    total_charge : int or None
        Total charge in elementary charges, if specified. Default is ``None``.
    total_multiplicity : int or None
        Spin multiplicity override. Default is ``None``.
    **kwargs : dict
        Forwarded to ``polarizability``.

    Returns
    -------
    dict
        Dimensionless ``refractive_index`` and per-component scalar and tensor
        polarizabilities in Å³, with ``_monomer1`` and subsequent suffixes.

    Notes
    -----
    Requires a QM backend that implements the requested calculation. The
    backend can write log and scratch files.
    """
    ri_data = {}

    if type(mols) is Chem.Mol: mols = [mols]
    mol_weight = [calc.molecular_weight(mol) for mol in mols]
    a_list = []
    
    for i, mol in enumerate(mols):
        polar_data = polarizability(mol, confId=confId, opt=opt, work_dir=work_dir, tmp_dir=tmp_dir, log_name='%s_%i' % (log_name, i), qm_solver=qm_solver, mp=mp,
                            opt_method=opt_method, opt_basis=opt_basis, opt_basis_gen=opt_basis_gen, 
                            geom_iter=geom_iter, geom_conv=geom_conv, geom_algorithm=geom_algorithm,
                            polar_method=polar_method, polar_basis=polar_basis, polar_basis_gen=polar_basis_gen,
                            total_charge=total_charge, total_multiplicity=total_multiplicity, **kwargs)

        a_list.append(polar_data['qm_polarizability'])
        for k in polar_data.keys(): ri_data['%s_monomer%i' % (k, i+1)] = polar_data[k]

    ri_data['refractive_index'] = calc.refractive_index(a_list, density, mol_weight, ratio=ratio)

    return ri_data


def abbe_number_cc2(mol, density, confId=0, opt=True, work_dir=None, tmp_dir=None, log_name='abbe_number_cc2', qm_solver='psi4',
        opt_method='wb97m-d3bj', opt_basis='6-31G(d,p)', opt_basis_gen={'Br': '6-31G(d,p)', 'I': 'lanl2dz'}, 
        geom_iter=50, geom_conv='QCHEM', geom_algorithm='RFO',
        polar_basis='6-311+G(2d,p)', polar_basis_gen={'Br': '6-311G(d,p)', 'I': 'lanl2dz'},
        total_charge=None, total_multiplicity=None, **kwargs):
    """Estimate the Abbe number from CC2 optical response.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Input molecule with the conformer selected by ``confId``.
    density : float
        Bulk mass density in g/cm³.
    confId : int
        RDKit conformer ID. Default is ``0``.
    opt : bool
        Optimize the selected conformer before calculating the property and
        write the resulting coordinates to the input molecule. Default is
        ``True``.
    work_dir : str or None
        Work directory path. Default is ``None``.
    tmp_dir : str or None
        Directory for temporary files. Default is ``None``.
    log_name : str
        Base name used for solver log output. Default is ``'abbe_number_cc2'``.
    qm_solver : str
        Quantum chemistry backend selector passed to QMw. Default is
        ``'psi4'``.
    opt_method : str
        Method for geometry optimization. Default is ``'wb97m-d3bj'``.
    opt_basis : str
        Using basis set in the optimize calculation.
        Default is ``'6-31G(d,p)'``.
    opt_basis_gen : dict
        Using basis set in the optimize calculation for each element. Default
        is ``{'Br': '6-31G(d,p)', 'I': 'lanl2dz'}``.
    geom_iter : int
        Maximum geometry optimization iterations. Default is ``50``.
    geom_conv : str
        Geometry convergence criterion passed to the wrapper. Default is
        ``'QCHEM'``.
    geom_algorithm : str
        Optimization step algorithm passed to the quantum chemistry wrapper.
        Default is ``'RFO'``.
    polar_basis : str
        Using basis set in the dynamic polarizability calculation.
        Default is ``'6-311+G(2d,p)'``.
    polar_basis_gen : dict
        Per-element basis overrides. Default is ``{'Br': '6-311G(d,p)',
        'I': 'lanl2dz'}``.
    total_charge : int or None
        Total charge in elementary charges, if specified. Default is ``None``.
    total_multiplicity : int or None
        Spin multiplicity override. Default is ``None``.
    **kwargs : dict
        Forwarded to ``QMw``.

    Returns
    -------
    dict
        Dimensionless ``abbe_number_cc2`` and ``refractive_index_cc2_*``
        values at 656, 589, and 486 nm, plus ``qm_polarizability_cc2_*`` in
        Å³. Returns an empty dictionary if optimization reports an error.

    Notes
    -----
    Requires a QM backend that implements the requested calculation. The
    backend can write log and scratch files.
    """
    abbe_data = {}

    if type(total_charge) is int:
        kwargs['charge'] = total_charge
    if type(total_multiplicity) is int:
        kwargs['multiplicity'] = total_multiplicity

    mol_weight = calc.molecular_weight(mol)

    psi4mol = QMw(mol, confId=confId, work_dir=work_dir, tmp_dir=tmp_dir, method=opt_method, basis=opt_basis, basis_gen=opt_basis_gen, qm_solver=qm_solver,
                    name=log_name, **kwargs)
    if opt:
        psi4mol.optimize(geom_iter=geom_iter, geom_conv=geom_conv, geom_algorithm=geom_algorithm)
        if psi4mol.error_flag:
            utils.radon_print('Psi4 optimization error in sim.qm.abbe_number_cc2.', level=2)
            return abbe_data

        coord = psi4mol.mol.GetConformer(confId).GetPositions()
        for j, atom in enumerate(psi4mol.mol.GetAtoms()):
            mol.GetConformer(confId).SetAtomPosition(j, Geom.Point3D(coord[j, 0], coord[j, 1], coord[j, 2]))

    psi4mol.basis = polar_basis
    psi4mol.basis_gen = polar_basis_gen

    alpha = psi4mol.cc2_polar(omega=[656, 589, 486])

    n_656 = calc.refractive_index(alpha[0], density, mol_weight)
    n_589 = calc.refractive_index(alpha[1], density, mol_weight)
    n_486 = calc.refractive_index(alpha[2], density, mol_weight)

    abbe_data = {
        'abbe_number_cc2': (n_589 - 1)/(n_486 - n_656),
        'refractive_index_cc2_656': n_656,
        'refractive_index_cc2_589': n_589,
        'refractive_index_cc2_486': n_486,
        'qm_polarizability_cc2_656': alpha[0],
        'qm_polarizability_cc2_589': alpha[1],
        'qm_polarizability_cc2_486': alpha[2],
    }

    del psi4mol
    gc.collect()

    return abbe_data


def polar_sos(res, wavelength=None):
    """Calculate polarizability via a sum over excited states.

    Use TD-DFT excitation energies and electric dipole transition moments.

    Parameters
    ----------
    res : sequence of dict
        Excited-state records including transition energies and dipole moments.
    wavelength : float or None
        Wavelength in nm for one calculation. Default is ``None`` for
        static polarizability.

    Returns
    -------
    alpha : float
        Isotropic dipole polarizability in Å³, calculated as one third of
        the tensor trace.
    tensor : numpy.ndarray
        Cartesian dipole polarizability tensor of shape (3, 3), in Å³.

    References
    ----------
    J. Phys. Chem. A 2004, 108, 11063-11072.
    """
    a_conv = 1.648777e-41    # a.u. -> C^2 m^2 J^-1
    pv = (a_conv*const.m2ang**3)/(4*np.pi*const.eps0)    # C^2 m^2 J^-1 -> angstrom^3 (polarizability volume)

    E = np.array([r['EXCITATION ENERGY'] for r in res])
    mu = np.array([r['ELECTRIC DIPOLE TRANSITION MOMENT (LEN)'] for r in res])
    
    if wavelength is None:
        tensor = 2*np.sum( (mu[:, np.newaxis, :] * mu[:, :, np.newaxis]) / E.reshape((-1,1,1)), axis=0 ) * pv
    else:
        Ep = const.h*const.c/(wavelength*1e-9) / 4.3597447222071e-18    # (J s) * (m/s) / (nm->m) = J -> hartree
        tensor = 2*np.sum( (mu[:, np.newaxis, :] * mu[:, :, np.newaxis]) / (E - (Ep**2)/E).reshape((-1,1,1)), axis=0 ) * pv
        
    alpha = np.mean(np.diag(tensor))
    
    return alpha, tensor


def polarizability_sos(mol, wavelength=None, confId=0, opt=True, work_dir=None, save_dir=None, tmp_dir=None, log_name='polarizability_sos', qm_solver='psi4',
        opt_method='wb97m-d3bj', opt_basis='6-31G(d,p)', opt_basis_gen={'Br': '6-31G(d,p)', 'I': 'lanl2dz'},
        geom_iter=50, geom_conv='QCHEM', geom_algorithm='RFO',
        td_method='cam-b3lyp-d3bj', td_basis='6-311+G(2d,p)', td_basis_gen={'Br': '6-311G(d,p)', 'I': 'lanl2dz'},
        n_state=1000, p_state=0.003, tda=False, tdscf_maxiter=60, td_output='polarizability_sos_tddft.json',
        total_charge=None, total_multiplicity=None, **kwargs):
    """Run excited-state calculations and estimate sum-over-states polarizability.

    Estimates static or dynamic electric dipole polarizability from TD-DFT
    excitation data.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Input molecule with the conformer selected by ``confId``.
    wavelength : float, sequence of float or None
        Wavelength [nm]. If None, static dipole polarizability is computed.
        Default is ``None``.
    confId : int
        RDKit conformer ID. Default is ``0``.
    opt : bool
        Optimize the selected conformer before calculating the property and
        write the resulting coordinates to the input molecule. Default is
        ``True``.
    work_dir : str or None
        Work directory path. Default is ``None``.
    save_dir : str or None
        Directory for saved results. If None, use work_dir
        when specified, otherwise use the current working
        directory. Default is ``None``.
    tmp_dir : str or None
        Directory for temporary files. Default is ``None``.
    log_name : str
        Base name used for solver log output. Default is
        ``'polarizability_sos'``.
    qm_solver : str
        Quantum chemistry backend selector passed to QMw. Default is
        ``'psi4'``.
    opt_method : str
        Using method in the optimize calculation.
        Default is ``'wb97m-d3bj'``.
    opt_basis : str
        Using basis set in the optimize calculation.
        Default is ``'6-31G(d,p)'``.
    opt_basis_gen : dict
        Using basis set in the optimize calculation for each element. Default
        is ``{'Br': '6-31G(d,p)', 'I': 'lanl2dz'}``.
    geom_iter : int
        Maximum geometry optimization iterations. Default is ``50``.
    geom_conv : str
        Geometry convergence criterion passed to the wrapper. Default is
        ``'QCHEM'``.
    geom_algorithm : str
        Optimization step algorithm passed to the quantum chemistry wrapper.
        Default is ``'RFO'``.
    td_method : str
        Method for the TD-DFT calculation.
        Default is ``'cam-b3lyp-d3bj'``.
    td_basis : str
        Using basis set in the TD-DFT calculation.
        Default is ``'6-311+G(2d,p)'``.
    td_basis_gen : dict
        Using basis set in the TD-DFT calculation for each element. Default is
        ``{'Br': '6-311G(d,p)', 'I': 'lanl2dz'}``.
    n_state : int
        Number of state in the TD-DFT calculation. Default is ``1000``.
    p_state : float
        Number of states, which is determined by [Num. of all excitation
        states] * p_state (float, 0.0 < p_state <= 1.0). p_state is given
        priority over n_state. Default is ``0.003``.
    tda : bool
        Run with Tamm-Dancoff approximation (TDA), uses random-phase
        approximation (RPA) when false. Default is ``False``.
    tdscf_maxiter : int
        Maximum number of iterations for the time-dependent SCF solver.
        Default is ``60``.
    td_output : str or None
        Output filename for the excited-state results. A falsy value
        suppresses the JSON file. Default is ``'polarizability_sos_tddft.json'``.
    total_charge : int or None
        Total charge in elementary charges, if specified. Default is ``None``.
    total_multiplicity : int or None
        Spin multiplicity override. Default is ``None``.
    **kwargs : dict
        Forwarded to ``QMw``.

    Returns
    -------
    dict
        Scalar and Cartesian tensor component values in Å³. Dynamic results
        have wavelength suffixes in nm. Returns an empty dictionary if
        optimization reports an error.

    Notes
    -----
    Requires a QM backend that implements the requested calculation. The
    backend can write log and scratch files.
    """
    polar_data = {}
    if wavelength is None:
        wavelength = [None]
    elif type(wavelength) is float or type(wavelength) is int:
        wavelength = [wavelength]

    if type(total_charge) is int:
        kwargs['charge'] = total_charge
    if type(total_multiplicity) is int:
        kwargs['multiplicity'] = total_multiplicity

    if save_dir is None:
        if work_dir is None:
            save_dir = os.getcwd()
        else:
            save_dir = work_dir

    psi4mol = QMw(mol, confId=confId, work_dir=work_dir, tmp_dir=tmp_dir, method=opt_method, basis=opt_basis, basis_gen=opt_basis_gen, qm_solver=qm_solver,
                    name=log_name, **kwargs)
    if opt:
        psi4mol.optimize(geom_iter=geom_iter, geom_conv=geom_conv, geom_algorithm=geom_algorithm)
        if psi4mol.error_flag:
            utils.radon_print('Psi4 optimization error in calc.polarizability_sos.', level=2)
            return polar_data

        coord = psi4mol.mol.GetConformer(confId).GetPositions()
        for i, atom in enumerate(psi4mol.mol.GetAtoms()):
            mol.GetConformer(confId).SetAtomPosition(i, Geom.Point3D(coord[i, 0], coord[i, 1], coord[i, 2]))

    psi4mol.method = td_method
    psi4mol.basis = td_basis
    psi4mol.basis_gen = td_basis_gen

    res = psi4mol.tddft(n_state=n_state, p_state=p_state, tda=tda, tdscf_maxiter=tdscf_maxiter)

    if psi4mol.error_flag:
        utils.radon_print('Psi4 TD-DFT calculation error in sim.qm.polarizability_sos.', level=2)

    for l in wavelength:
        alpha, tensor = polar_sos(res, wavelength=l)

        if l is None:
            p_data = {
                'qm_polarizability_sos': alpha,
                'qm_polarizability_sos_xx': tensor[0, 0],
                'qm_polarizability_sos_yy': tensor[1, 1],
                'qm_polarizability_sos_zz': tensor[2, 2],
                'qm_polarizability_sos_xy': (tensor[0, 1]+tensor[1, 0])/2,
                'qm_polarizability_sos_xz': (tensor[0, 2]+tensor[2, 0])/2,
                'qm_polarizability_sos_yz': (tensor[1, 2]+tensor[2, 1])/2,
            }
            polar_data.update(p_data)

        else:
            p_data = {
                'qm_polarizability_sos_%i' % int(l): alpha,
                'qm_polarizability_sos_%i_xx' % int(l): tensor[0, 0],
                'qm_polarizability_sos_%i_yy' % int(l): tensor[1, 1],
                'qm_polarizability_sos_%i_zz' % int(l): tensor[2, 2],
                'qm_polarizability_sos_%i_xy' % int(l): (tensor[0, 1]+tensor[1, 0])/2,
                'qm_polarizability_sos_%i_xz' % int(l): (tensor[0, 2]+tensor[2, 0])/2,
                'qm_polarizability_sos_%i_yz' % int(l): (tensor[1, 2]+tensor[2, 1])/2,
            }
            polar_data.update(p_data)

    if td_output:
        json_data = {}
        for i, r in enumerate(res):
            r['ELECTRIC DIPOLE TRANSITION MOMENT (LEN)'] = ','.join(str(x) for x in r['ELECTRIC DIPOLE TRANSITION MOMENT (LEN)'])
            r['ELECTRIC DIPOLE TRANSITION MOMENT (VEL)'] = ','.join(str(x) for x in r['ELECTRIC DIPOLE TRANSITION MOMENT (VEL)'])
            r['MAGNETIC DIPOLE TRANSITION MOMENT'] = ','.join(str(x) for x in r['MAGNETIC DIPOLE TRANSITION MOMENT'])
            del r['RIGHT EIGENVECTOR ALPHA']
            del r['LEFT EIGENVECTOR ALPHA']
            del r['RIGHT EIGENVECTOR BETA']
            del r['LEFT EIGENVECTOR BETA']
            json_data['Excitation state %i' % (i+1)] = r

        with open(os.path.join(save_dir, td_output), 'w') as fh:
            json.dump(json_data, fh, ensure_ascii=False, indent=4, separators=(',', ': '))

    del psi4mol
    gc.collect()

    return polar_data


def refractive_index_sos(mols, density, ratio=None, wavelength=None, confId=0, opt=True, work_dir=None, tmp_dir=None, log_name='refractive_index_sos',
        qm_solver='psi4', opt_method='wb97m-d3bj', opt_basis='6-31G(d,p)', opt_basis_gen={'Br': '6-31G(d,p)', 'I': 'lanl2dz'},
        geom_iter=50, geom_conv='QCHEM', geom_algorithm='RFO',
        td_method='cam-b3lyp-d3bj', td_basis='6-311+G(2d,p)', td_basis_gen={'Br': '6-311G(d,p)', 'I': 'lanl2dz'},
        n_state=1000, p_state=None, tda=False, tdscf_maxiter=60, td_output='refractive_index_sos_tddft.json',
        total_charge=None, total_multiplicity=None, **kwargs):
    """Estimate wavelength-dependent refractive index from sum-over-states
    polarizability.

    Uses TD-DFT excitation data for each component.

    Parameters
    ----------
    mols : rdkit.Chem.Mol or iterable of rdkit.Chem.Mol
        One molecule or a reusable collection in composition order. Each
        molecule must have the conformer selected by ``confId``.
    density : float
        Bulk mass density in g/cm³.
    ratio : list, numpy.ndarray or None
        Composition weights in molecule order, passed to
        ``core.calc.refractive_index``. Default is ``None`` for equal weights.
    wavelength : float, sequence of float or None
        Wavelength or wavelengths in nm. Default is ``None`` for static
        refractive index.
    confId : int
        RDKit conformer ID. Default is ``0``.
    opt : bool
        Optimize each selected conformer before calculating the property and
        write the resulting coordinates to its input molecule. Default is
        ``True``.
    work_dir : str or None
        Work directory path. Default is ``None``.
    tmp_dir : str or None
        Directory for temporary files. Default is ``None``.
    log_name : str
        Base name used for solver log output. Default is
        ``'refractive_index_sos'``.
    qm_solver : str
        Quantum chemistry backend selector passed to QMw. Default is
        ``'psi4'``.
    opt_method : str
        Method for geometry optimization. Default is ``'wb97m-d3bj'``.
    opt_basis : str
        Using basis set in the optimize calculation.
        Default is ``'6-31G(d,p)'``.
    opt_basis_gen : dict
        Using basis set in the optimize calculation for each element. Default
        is ``{'Br': '6-31G(d,p)', 'I': 'lanl2dz'}``.
    geom_iter : int
        Maximum geometry optimization iterations. Default is ``50``.
    geom_conv : str
        Geometry convergence criterion passed to the wrapper. Default is
        ``'QCHEM'``.
    geom_algorithm : str
        Optimization step algorithm passed to the quantum chemistry wrapper.
        Default is ``'RFO'``.
    td_method : str
        Using method in the TD-DFT calculation.
        Default is ``'cam-b3lyp-d3bj'``.
    td_basis : str
        Using basis set in the TD-DFT calculation.
        Default is ``'6-311+G(2d,p)'``.
    td_basis_gen : dict
        Using basis set in the TD-DFT calculation for each element. Default is
        ``{'Br': '6-311G(d,p)', 'I': 'lanl2dz'}``.
    n_state : int
        Number of state in the TD-DFT calculation. Default is ``1000``.
    p_state : float or None
        Fraction of excited states passed to the time-dependent solver.
        Default is ``None`` to use ``n_state``.
    tda : bool
        Run with Tamm-Dancoff approximation (TDA), uses random-phase
        approximation (RPA) when false. Default is ``False``.
    tdscf_maxiter : int
        Maximum number of iterations for the time-dependent SCF solver.
        Default is ``60``.
    td_output : str or None
        Output filename for the excited-state results. A falsy value
        suppresses the JSON file. Default is ``'refractive_index_sos_tddft.json'``.
    total_charge : int or None
        Total charge in elementary charges, if specified. Default is ``None``.
    total_multiplicity : int or None
        Spin multiplicity override. Default is ``None``.
    **kwargs : dict
        Forwarded to ``polarizability_sos``.

    Returns
    -------
    dict
        Dimensionless ``refractive_index_sos`` for the static
        result and ``refractive_index_sos_*`` for dynamic
        results with integer wavelength suffixes in nm,
        plus per-component polarizability fields in Å³.

    Notes
    -----
    Requires a QM backend that implements the requested calculation. The
    backend can write log and scratch files.
    """
    if wavelength is None:
        wavelength = [None]
    elif type(wavelength) is float or type(wavelength) is int:
        wavelength = [wavelength]

    if type(mols) is Chem.Mol: mols = [mols]
    mol_weight = [calc.molecular_weight(mol) for mol in mols]

    p_data = {}
    a_list = []
    for i, mol in enumerate(mols):
        polar_data = polarizability_sos(mol, wavelength=wavelength, confId=confId, opt=opt, work_dir=work_dir, tmp_dir=tmp_dir,
                                log_name='%s_%i' % (log_name, i), qm_solver=qm_solver, opt_method=opt_method, opt_basis=opt_basis, opt_basis_gen=opt_basis_gen,
                                geom_iter=geom_iter, geom_conv=geom_conv, geom_algorithm=geom_algorithm,
                                td_method=td_method, td_basis=td_basis, td_basis_gen=td_basis_gen,
                                n_state=n_state, p_state=p_state, tda=tda, tdscf_maxiter=tdscf_maxiter, td_output=td_output,
                                total_charge=total_charge, total_multiplicity=total_multiplicity, **kwargs)

        for k, v in polar_data.items():
            p_data['%s_monomer%i' % (k, i+1)] = v

        a_tmp = []
        for l in wavelength:
            if l is None:
                a_tmp.append(polar_data['qm_polarizability_sos'])
            else:
                a_tmp.append(polar_data['qm_polarizability_sos_%i' % int(l)])
        a_list.append(a_tmp)
    a_list = np.array(a_list)

    ri_data = {}
    for i, l in enumerate(wavelength): 
        if l is None:
            ri_data['refractive_index_sos'] = calc.refractive_index(a_list[:, i], density, mol_weight, ratio=ratio)
        else:
            ri_data['refractive_index_sos_%i' % int(l)] = calc.refractive_index(a_list[:, i], density, mol_weight, ratio=ratio)

    ri_data.update(p_data)

    return ri_data


def abbe_number_sos(mols, density, ratio=None, confId=0, opt=True, work_dir=None, tmp_dir=None, log_name='abbe_number_sos', qm_solver='psi4',
        opt_method='wb97m-d3bj', opt_basis='6-31G(d,p)', opt_basis_gen={'Br': '6-31G(d,p)', 'I': 'lanl2dz'},
        geom_iter=50, geom_conv='QCHEM', geom_algorithm='RFO',
        td_method='cam-b3lyp-d3bj', td_basis='6-311+G(2d,p)', td_basis_gen={'Br': '6-311G(d,p)', 'I': 'lanl2dz'},
        n_state=1000, p_state=0.003, tda=False, tdscf_maxiter=60, td_output='abbe_number_sos_tddft.json',
        total_charge=None, total_multiplicity=None, **kwargs):
    """Estimate the Abbe number from sum-over-states refractive indices.

    Uses TD-DFT polarizabilities at 656, 589, and 486 nm.

    Parameters
    ----------
    mols : rdkit.Chem.Mol or iterable of rdkit.Chem.Mol
        One molecule or a reusable collection in composition order. Each
        molecule must have the conformer selected by ``confId``.
    density : float
        Bulk mass density in g/cm³.
    ratio : list, numpy.ndarray or None
        Composition weights in molecule order, passed to
        ``core.calc.refractive_index``. Default is ``None`` for equal weights.
    confId : int
        RDKit conformer ID. Default is ``0``.
    opt : bool
        Optimize each selected conformer before calculating the property and
        write the resulting coordinates to its input molecule. Default is
        ``True``.
    work_dir : str or None
        Work directory path. Default is ``None``.
    tmp_dir : str or None
        Directory for temporary files. Default is ``None``.
    log_name : str
        Base name used for solver log output. Default is ``'abbe_number_sos'``.
    qm_solver : str
        Quantum chemistry backend selector passed to QMw. Default is
        ``'psi4'``.
    opt_method : str
        Using method in the optimize calculation.
        Default is ``'wb97m-d3bj'``.
    opt_basis : str
        Using basis set in the optimize calculation.
        Default is ``'6-31G(d,p)'``.
    opt_basis_gen : dict
        Using basis set in the optimize calculation for each element. Default
        is ``{'Br': '6-31G(d,p)', 'I': 'lanl2dz'}``.
    geom_iter : int
        Maximum geometry optimization iterations. Default is ``50``.
    geom_conv : str
        Geometry convergence criterion passed to the wrapper. Default is
        ``'QCHEM'``.
    geom_algorithm : str
        Optimization step algorithm passed to the quantum chemistry wrapper.
        Default is ``'RFO'``.
    td_method : str
        Using method in the TD-DFT calculation.
        Default is ``'cam-b3lyp-d3bj'``.
    td_basis : str
        Using basis set in the TD-DFT calculation.
        Default is ``'6-311+G(2d,p)'``.
    td_basis_gen : dict
        Using basis set in the TD-DFT calculation for each element. Default is
        ``{'Br': '6-311G(d,p)', 'I': 'lanl2dz'}``.
    n_state : int
        Number of state in the TD-DFT calculation. Default is ``1000``.
    p_state : float
        Number of states, which is determined by [Num. of all excitation
        states] * p_state (float, 0.0 < p_state <= 1.0). p_state is given
        priority over n_state. Default is ``0.003``.
    tda : bool
        Run with Tamm-Dancoff approximation (TDA), uses random-phase
        approximation (RPA) when false. Default is ``False``.
    tdscf_maxiter : int
        Maximum number of iterations for the time-dependent SCF solver.
        Default is ``60``.
    td_output : str or None
        Output filename for the excited-state results. A falsy value
        suppresses the JSON file. Default is ``'abbe_number_sos_tddft.json'``.
    total_charge : int or None
        Total charge in elementary charges, if specified. Default is ``None``.
    total_multiplicity : int or None
        Spin multiplicity override. Default is ``None``.
    **kwargs : dict
        Forwarded to ``refractive_index_sos``.

    Returns
    -------
    dict
        Dimensionless ``abbe_number_sos`` and ``refractive_index_sos_*`` at
        the three wavelengths, plus per-component polarizabilities in Å³.

    Notes
    -----
    Requires a QM backend that implements the requested calculation. The
    backend can write log and scratch files.
    """
    if type(mols) is Chem.Mol: mols = [mols]
    mol_weight = [calc.molecular_weight(mol) for mol in mols]

    ri_data = refractive_index_sos(mols, density=density, ratio=ratio, wavelength=[656, 589, 486], confId=confId,
                            opt=opt, work_dir=work_dir, tmp_dir=tmp_dir, log_name=log_name, qm_solver=qm_solver,
                            opt_method=opt_method, opt_basis=opt_basis, opt_basis_gen=opt_basis_gen,
                            geom_iter=geom_iter, geom_conv=geom_conv, geom_algorithm=geom_algorithm,
                            td_method=td_method, td_basis=td_basis, td_basis_gen=td_basis_gen,
                            n_state=n_state, p_state=p_state, tda=tda, tdscf_maxiter=tdscf_maxiter, td_output=td_output,
                            total_charge=total_charge, total_multiplicity=total_multiplicity, **kwargs)

    n_656 = ri_data['refractive_index_sos_656']
    n_589 = ri_data['refractive_index_sos_589']
    n_486 = ri_data['refractive_index_sos_486']

    abbe_data = {
        'abbe_number_sos': (n_589 - 1)/(n_486 - n_656),
        **ri_data
    }

    return abbe_data

