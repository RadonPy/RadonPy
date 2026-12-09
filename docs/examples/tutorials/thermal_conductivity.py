"""Compare reverse NEMD, Langevin NEMD and Green–Kubo transport."""

from equilibration import finite_summary, model_metadata
from tutorial_common import (TC_PROTOCOL, engine_args, finite_table, main, record_json,
                             runtime_options, specification, state_from, validate_model, write_molecule, write_plot)

GK_MODEL = dict(pair_style="lj/charmm/coul/charmm", cutoff_in=8.0, cutoff_out=12.0, kspace_enabled=False)

SPEC = specification("S03", __doc__, "PE", {
    "mp": {"smoke": {"step": 2000, "time_step": 0.1, "rep": 2, "decomp": False},
           "scientific": dict(TC_PROTOCOL, decomp=False)},
    "decomposition": {"smoke": {"step": 2000, "step_decomp": 2000, "time_step": 0.1, "rep": 2,
                                "decomp": True}, "scientific": dict(TC_PROTOCOL, decomp=True)},
    "langevin": {"smoke": {"step": 2000, "time_step": 0.1, "rep": 2, "decomp": False},
                 "scientific": {"step": 10000000, "time_step": 0.2, "rep": 3, "decomp": False}},
    "gk": {"smoke": {"step": 2000, "time_step": 0.2, "hfsample": 5, "hfcorrlen": 100, **GK_MODEL},
           "scientific": {"step": 10000000, "time_step": 0.2, "hfsample": 5, "hfcorrlen": 5000, **GK_MODEL}},
}, backend="lammps", inputs={stage: dict(smoke="S02", scientific="S02")
                              for stage in ("mp", "decomposition", "langevin", "gk")},
    extra={**runtime_options("lammps"), "axis": dict(default="x", choices=("x", "y", "z")),
           "analysis_init": dict(default=4000, type=int, help="First production thermo record for the fit"),
           "analysis_last": dict(default=None, type=int, help="Exclusive end position for the two fits"),
           "intermolecular": dict(default=False, action="store_true",
                                  help="Explicitly request the supported CPU decomposition path")})


def transport_thermo(blocks, stage, axis):
    import pandas as pd

    nblocks = 2 if stage == "decomposition" else 1
    if len(blocks) < nblocks:
        raise ValueError("Missing production or decomposition thermo block.")
    flux = ["v_heatfin", "v_heatfout"] if stage == "langevin" else ["v_heatflux"]
    columns = ["Step", "Time", "Temp", "L" + axis, *flux]
    if nblocks == 2:
        columns.append("Volume")
    selected = [finite_table(block.assign(Step=block.index), columns) for block in blocks[-nblocks:]]
    for frame in selected:
        if (frame["Time"].diff().iloc[1:] <= 0).any() or (frame["Step"].diff().iloc[1:] <= 0).any():
            raise ValueError("Thermo time and step must increase within each block.")
        if (frame["L" + axis] <= 0).any() or (nblocks == 2 and (frame["Volume"] <= 0).any()):
            raise ValueError("Thermo box length and volume must be positive.")
    if nblocks == 2:
        left, right = selected
        for key in ("Time", "Step"):
            if right[key].iloc[0] < left[key].iloc[-1]:
                raise ValueError("Thermo blocks overlap beyond their shared boundary.")
    return pd.concat(selected, sort=False) if nblocks == 2 else selected[0], flux


def block_profile(path, header_size, columns):
    import numpy as np

    with path.open(encoding="utf-8") as stream:
        values = (line.split() for line in stream if line.strip() and not line.startswith("#"))
        steps, blocks = [], []
        for header in values:
            if len(header) != header_size:
                raise ValueError(f"Invalid block header in {path.name}.")
            step, count = map(int, header[:2])
            if count <= 0 or (steps and step <= steps[-1]) or not np.isfinite(list(map(float, header))).all():
                raise ValueError(f"Invalid block size or timestep in {path.name}.")
            rows = [next(values, []) for _ in range(count)]
            if any(len(row) != columns for row in rows):
                raise ValueError(f"Invalid or truncated block in {path.name}.")
            data = np.array(rows, dtype=float)
            if not np.isfinite(data).all() or not np.array_equal(data[:, 0], np.arange(1, count + 1)):
                raise ValueError(f"Invalid row indices or nonfinite values in {path.name}.")
            steps.append(step)
            blocks.append(data)
    if not blocks:
        raise ValueError(f"No complete block in {path.name}.")
    return steps, blocks


def temperature_blocks(path, stage):
    import numpy as np

    with path.open(encoding="utf-8") as stream:
        next(stream)
        next(stream)
        labels = next(stream).split()[1:]
    if labels not in (["Chunk", "Coord1", "Ncount", "temp"],
                      ["Chunk", "Coord1", "Ncount", "temp", "density/mass"],
                      ["Chunk", "Coord1", "Ncount", "v_temp", "density/mass"]):
        raise ValueError("Unexpected temperature profile columns.")
    steps, blocks = block_profile(path, 3, len(labels))
    coord = blocks[0][:, 1]
    minimum = 12 if stage == "langevin" else 8
    if (len(coord) < minimum or not (np.diff(coord) > 0).all()
            or not all(np.array_equal(block[:, 1], coord) and (block[:, 2] >= 0).all() for block in blocks)):
        raise ValueError("Inconsistent or insufficient temperature slab coordinates.")
    return steps


def decomposition_profiles(analyzer, paths, thermo, scientific):
    import numpy as np

    left, right = (analyzer.read_ave(str(path)) for path in paths)
    for frame in (left, right):
        if (frame is None or frame.shape[1] not in (9, 10, 11, 12) or len(frame) < 2
                or not frame.index.is_unique or not frame.index.is_monotonic_increasing
                or not np.isfinite(frame.to_numpy(dtype=float)).all()):
            raise ValueError("Invalid native decomposition profile.")
    if (left.shape != right.shape or not left.index.equals(right.index)
            or left.index[0] <= thermo["Step"].iloc[0] or left.index[-1] != thermo["Step"].iloc[-1]):
        raise ValueError("Left and right profiles must cover the same decomposition steps.")
    if scientific:
        for profile in (left, right):
            groups = {9: list(range(9)), 10: [0], 11: [0, 1, 2, 5, 6, 7, 8, 9, 10], 12: [0]}
            denom = profile.iloc[:, groups[profile.shape[1]]].to_numpy(dtype=float).sum()
            if not np.isfinite(denom) or denom == 0:
                raise ValueError("Component decomposition has a zero or nonfinite denominator.")
    return len(left)


def fit_transport(analyzer, frame, profile_steps, options, destination):
    init, last = options["analysis_init"], options["analysis_last"]
    if (init < 0 or (last is not None and not init < last <= min(len(frame), len(profile_steps)))
            or frame["Time"].iloc[init:last].nunique() < 11 or len(profile_steps[init:last]) < 11):
        raise ValueError("The thermo and temperature profile windows each require 11 independent samples.")
    analyzer.calc_tc(init=init, last=last, decomp=options["stage"] == "decomposition",
                     save=True, save_name=str(destination))
    values = {**analyzer.prop_df.iloc[0].to_dict(), **analyzer.conv_df.iloc[0].to_dict()}
    if len(finite_summary(values, required=("thermal_conductivity",))) != len(values):
        raise ValueError("The conductivity fit or component decomposition returned nonfinite diagnostics.")
    return dict(values, Tgrad_check=bool(analyzer.Tgrad_data.get("Tgrad_check", False)),
                analysis_window={"start": init, "stop_exclusive": last,
                                 "thermo_records": len(frame.iloc[init:last]),
                                 "temperature_blocks": len(profile_steps[init:last])})


def execute(options, run, parent):
    import numpy as np
    import pandas as pd
    from radonpy.sim.preset import tc
    model = state_from(parent, backend="lammps")
    stage = options["stage"]
    stage_settings = dict(SPEC["stages"][stage][options["mode"]])
    if options["intermolecular"] and stage != "decomposition":
        raise ValueError("--intermolecular applies to decomposition only.")
    if options["intermolecular"]:
        if options["gpu"]:
            raise ValueError("Intermolecular decomposition requires CPU TALLY support.")
        stage_settings["decomp_intermol"] = True
    work = run / "work"
    args = dict(work_dir=str(work), save_dir=str(run / "save"), solver_path=options["solver_path"], no_traj=True)
    if stage == "gk":
        job = tc.EMD_GK(model, **args, **{key: stage_settings.pop(key) for key in
                                        ("pair_style", "cutoff_in", "cutoff_out")})
        stage_settings.pop("kspace_enabled")
    elif stage == "langevin":
        job = tc.NEMD_Langevin(model, axis=options["axis"], **args)
    else:
        job = tc.NEMD_MP(model, axis=options["axis"], **args)
    result = job.exec(**stage_settings, **engine_args(options))
    validate_model(result, periodic=True)
    analyzer = job.analyze()
    roles = {"cell": write_molecule(result, run / "save" / "cell.json")}
    diagnostics = {}
    if stage == "gk":
        raw = np.loadtxt(work / job.kappa_file, comments="#", ndmin=2)
        if raw.shape[1] != 5 or len(raw) < 2 or not np.isfinite(raw).all():
            raise ValueError("Expected finite Green–Kubo kappa records from the native profile.")
        frame = pd.DataFrame(raw, columns=["Step", "kappa_x", "kappa_y", "kappa_z", "kappa_mean"])
        chart = write_plot(frame, "Step", ["kappa_x", "kappa_y", "kappa_z"],
                           run / "analyze" / "kappa.png", "Integrated conductivity (W/(m K))",
                           f"{options['material']} {options['mode']} Green–Kubo")
        corr = work / job.autocorr_file
        steps, blocks = block_profile(corr, 2, 6)
        for block in blocks:
            if (len(block) != stage_settings["hfcorrlen"]
                    or not np.array_equal(block[:, 1], np.arange(len(block)) * stage_settings["hfsample"])
                    or (block[:, 2] < 0).any() or block[0, 2] <= 0):
                raise ValueError("Invalid native Green–Kubo lag or sample counts.")
        if steps[-1] != raw[-1, 0]:
            raise ValueError("Green–Kubo correlation and kappa endpoints differ.")
        diagnostics.update(pair_style=job.pair_style, cutoff_in_A=job.cutoff_in,
                           cutoff_out_A=job.cutoff_out, kspace_enabled=False,
                           correlation_blocks=len(steps), correlation_rows_per_block=len(blocks[-1]),
                           correlation_last_step=steps[-1])
        roles.update(correlation=corr, kappa_profile=work/job.kappa_file, plot=chart)
    else:
        frame, flux = transport_thermo(analyzer.dfs, stage, options["axis"])
        chart = write_plot(frame, "Time", flux, run / "analyze" / "heat_flux.png",
                           "Integrated heat flux (J/m²)", f"{options['material']} {options['mode']} full trace", "Time (fs)")
        profile = work / job.tprof_file
        steps = temperature_blocks(profile, stage)
        if len(steps) < 2 or steps[0] < frame["Step"].iloc[0] or steps[-1] > frame["Step"].iloc[-1]:
            raise ValueError("Temperature profile does not cover the transport run.")
        diagnostics["temperature_blocks"] = len(steps)
        roles.update(plot=chart, temperature_profile=profile)
        scientific = options["mode"] == "scientific"
        if stage == "decomposition":
            files = [work/job.lJprof_file, work/job.rJprof_file]
            diagnostics["decomposition_records"] = decomposition_profiles(analyzer, files, analyzer.dfs[-1].assign(Step=analyzer.dfs[-1].index), scientific)
            diagnostics["decomposition_window"] = "entire left and right decomposition profiles"
            roles.update({f"decomposition_{i}": path for i, path in enumerate(files)})
        if scientific:
            details = fit_transport(analyzer, frame, steps, options, run / "analyze")
            summary = run / "analyze" / "conductivity.json"
            record_json(summary, details)
            diagnostics["analysis_window"] = details["analysis_window"]
            roles["conductivity"] = summary
    table = run / "analyze" / "transport_trace.csv"
    frame.to_csv(table, index=False)
    roles["trace"] = table
    return {"model": model_metadata(parent), "scope": "finite native transport signals; review convergence",
            "records": len(frame), **diagnostics}, roles


if __name__ == "__main__":
    raise SystemExit(main(SPEC, execute))
