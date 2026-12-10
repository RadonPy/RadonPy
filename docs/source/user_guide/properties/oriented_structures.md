# Oriented structures and deformation

## Quantities and prerequisites

Cell deformation can induce chain alignment and change directional response. Start with a prepared periodic cell, complete topology and a reliable trajectory. Specify the deformation axis, strain rate, remapping rule and relaxation schedule. Report strain as fractional length change and identify each direction by cell axis.

## Workflow and standard settings

{py:class}`radonpy.sim.preset.elong.Deformation` generates deformation and relaxation stages. {py:meth}`radonpy.sim.preset.elong.Deformation.exec_deform` defaults include a 1 fs step, deformation rate `5e-6`, 100,000 deformation steps and 500,000 relaxation steps. The core AutoMD stages contain no standard orientation protocol. Use {py:class}`radonpy.sim.preset.elong.further_Additional` for supported follow-up stages and {py:class}`radonpy.sim.preset.elong.Deformation_Analysis` for trace analysis. Keep the stage-specific final structures, logs and trajectories.

## Quality and backend

Inspect box length, achieved strain, stress and order by axis and sampling window. Check periodic images, pressure controls and relaxation. The GROMACS adapter supports a subset, including isotropic final-box change in NVT or a single-axis strain rate with `remap x` in compatible NVT/NPT stages. The deformed axis cannot be pressure controlled. Experimental elasticity prototypes are described in [advanced workflows](../advanced.md). See also [backend support](../backend_support.md).
