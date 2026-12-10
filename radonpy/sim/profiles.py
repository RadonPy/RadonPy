#  Copyright (c) 2025. RadonPy developers. All rights reserved.
#  Use of this source code is governed by a BSD-3-style
#  license that can be found in the LICENSE file.

# ******************************************************************************
# sim.profiles module
# ******************************************************************************
"""Share interaction-model profiles between molecular dynamics backends.

Notes
-----
The default uses LAMMPS CHARMM Lennard-Jones energy switching with PPPM.
GROMACS uses a potential switch with a different switching polynomial and PME
at the same requested tolerance. The portable profile is intended for comparing
a common interaction model across engines.
"""

PROFILES = (None, 'portable')


def apply_profile(md):
    """Apply the declared interaction profile to the MD object in place.

    Parameters
    ----------
    md : MD
        Workflow with nonbonded settings and an optional interaction_profile
        attribute.

    Returns
    -------
    MD
        The same configuration after profile processing.

    Raises
    ------
    ValueError
        If the profile name is unknown.
    NotImplementedError
        If the portable profile is used without a periodic cell.

    Notes
    -----
    None preserves the existing settings. Portable uses a 12 Å cutoff without
    shift, switch, or tail correction, arithmetic mixing, AMBER 1–4 scaling,
    and tight PPPM/PME tolerance. A packing workflow using lj/cut retains its
    short-range pair style and cutoff settings. Numerical equality across
    engines also depends on discretization and engine options.
    """
    profile = getattr(md, 'interaction_profile', None)
    if profile not in PROFILES:
        raise ValueError('Unknown interaction_profile: %s' % profile)
    if profile is None:
        return md
    if not md.pbc:
        raise NotImplementedError('The portable interaction profile requires a periodic cell')
    # Packing deliberately uses short-range LJ without electrostatics.
    if md.pair_style != 'lj/cut':
        md.pair_style = 'lj/cut/coul/long'
        md.cutoff_in = 12.0
        md.cutoff_out = 12.0
        md.kspace_style = 'pppm'
        md.kspace_style_accuracy = '1e-8'
    md.pair_modify = 'mix arithmetic shift no tail no'
    md.special_bonds = 'amber'
    return md
