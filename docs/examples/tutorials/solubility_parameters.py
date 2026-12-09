"""Replay a matching equilibrium trajectory to estimate cohesive energy density."""

import shutil
from equilibration import finite_summary, model_metadata
from tutorial_common import (SP_SAMPLE_CAP, artifact, engine_args, main, record_json,
                             runtime_options, specification, state_from)


SPEC = specification("S05", __doc__, "PS", {
    "rerun": {"smoke": {"analysis_init": 0, "intramolecular_sample_cap": SP_SAMPLE_CAP},
              "scientific": {"analysis_init": 2000, "intramolecular_sample_cap": SP_SAMPLE_CAP}},
}, backend="lammps", inputs={"rerun": {"smoke": "S02", "scientific": "S02"}},
    extra={**runtime_options("lammps"),
           "analysis_init": dict(default=None, type=int, help="First rerun record"),
           "analysis_last": dict(default=None, type=int, help="Exclusive stop record")})


def run_sp(options, run, parent, backend):
    import numpy as np
    import pandas as pd
    from mdtraj.formats import XTCTrajectoryFile
    from rdkit import Chem
    from radonpy.sim.preset import sp
    mol = state_from(parent, backend=backend)
    work = run / "work"
    trajectory = artifact(parent, "trajectory")
    thermo = artifact(parent, "thermo_log")
    artifact(parent, "topology")
    artifact(parent, "pdb")
    index = 3
    init = options["analysis_init"]
    if init is None:
        init = 0 if options["mode"] == "smoke" else 2000
    last = options["analysis_last"]
    if last is not None and last <= init + 2:
        raise ValueError("Choose at least three successive frames.")
    with XTCTrajectoryFile(str(trajectory)) as stream:
        n = len(stream)
        sample, _, _, box = stream.read(n_frames=1)
    if min(last if last is not None else n, n)-init < 3 or sample.shape[1] != mol.GetNumAtoms():
        raise ValueError("Insufficient matching trajectory frames for the selected analysis bounds.")
    if not np.isfinite(box).all() or (np.linalg.det(box) <= 0).any():
        raise ValueError("The trajectory requires finite, positive box volumes.")
    shutil.copy2(trajectory, work / "eq3.xtc")
    shutil.copy2(thermo, work / ("eq3.log.gmx.json" if backend == "gromacs" else "eq3.log"))
    if backend == "lammps":
        shutil.copy2(artifact(parent, "dump"), work / "eq3.dump")
    job = sp.Rerun(mol, idx=index, work_dir=str(work), solver=backend,
                   solver_path=options["solver_path"],
                   interaction_profile=parent[1]["model"].get("interaction_profile"))
    window = dict(init=init, last=last, width=min(2000, max(2, n-init-1)),
                  f_width=min(2000, max(2, n-init-1)), save=True)
    result, values = job.exec(temp=300, press=1, eq_step=0.0001 if options["mode"] == "smoke" else 5,
                              analysis_kwargs=window, **engine_args(options))
    if result is None:
        raise ValueError("Rerun returned no molecular state.")
    clean = finite_summary(values)
    property_keys = [name for name in values if name.lower().startswith(("sp_", "ced", "sp"))]
    if not property_keys or any(name not in clean for name in property_keys):
        pd.DataFrame([values]).to_csv(run / "analyze" / "solubility_diagnostic.csv", index=False)
        missing = sorted(set(property_keys)-clean.keys())
        raise ValueError(f"Missing or non-finite solubility/CED components ({', '.join(missing)}). "
                         "Inspect solubility_diagnostic.csv and the native rerun log.")
    table = run / "analyze" / "solubility.csv"
    pd.DataFrame([clean]).to_csv(table, index=False)
    molecules = len(Chem.GetMolFrags(mol))
    trace = run / "analyze" / "sampling.json"
    record_json(trace, dict(trajectory_frames=n, molecule_count=molecules,
                            intramolecular_molecules=min(SP_SAMPLE_CAP, molecules),
                            init=init, last=last, units="CED: J/cm³; SP: MPa½"))
    return {"model": model_metadata(parent), "scope": "rerun with matching trajectory and frame volumes",
            "records": n, "analysis_init": init, "analysis_last": last}, {"properties": table, "sampling": trace}


def execute(options, run, parent):
    return run_sp(options, run, parent, "lammps")


if __name__ == "__main__":
    raise SystemExit(main(SPEC, execute))
