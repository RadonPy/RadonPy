# Simulation cells

Use {py:func}`radonpy.core.poly.amorphous_cell` for random packing and {py:func}`radonpy.core.poly.amorphous_mixture_cell` to control component counts. Use {py:func}`radonpy.core.poly.nematic_cell` or {py:func}`radonpy.core.poly.nematic_mixture_cell` for oriented starts. Keep copies of the original chains and check the realized counts after packing. Document mixtures in molecule counts and derive mass or mole fractions separately when required.

The initial density is a packing input in g/cm³. The [AutoMD recipe](automd.md) starts at 0.05, whereas `amorphous_cell` defaults to 0.1. The material density is obtained after equilibration and analysis. If packing fails, inspect each chain geometry, start at lower density, or try a new seed. Check close neighbors using periodic images as well as the coordinates inside the box. Check total charge, finite coordinates and the box lengths. GROMACS requires orthorhombic periodic cells with each edge greater than twice the outer cutoff for all stages.

For anisotropic, crystalline or single-chain models, choose a construction method appropriate for the geometry. {py:func}`radonpy.core.poly.super_cell` replicates an existing periodic cell. A larger repetition changes size and counts while retaining the periodic motif. See [advanced workflows](advanced.md) for oriented and biomolecular systems.
