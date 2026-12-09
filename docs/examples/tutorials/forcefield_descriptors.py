"""Generate FF parameter distributions and named descriptors without an MD engine."""

from tutorial_common import (MATERIALS, build_chain, main, record_json, specification, write_plot)

SPEC = specification("I01", __doc__, "PE", {
    "descriptors": {"smoke": {"cyclic": 4, "centers": 8, "workers": 1},
                    "scientific": {"cyclic": 10, "centers": 20, "workers": 1}},
}, extra={"ignore_h": dict(default=False, action="store_true"),
          "no_polar": dict(default=False, action="store_true"),
          "workers": dict(default=1, type=int, help="Number of spawned workers for scaled parameters")})


def execute(options, run, parent):
    import numpy as np
    import pandas as pd
    from radonpy.ff.descriptor import FF_descriptor
    from radonpy.ff.gaff2_mod import GAFF2_mod
    if options["workers"] < 1:
        raise ValueError("Worker count must be positive.")
    polar = not options["no_polar"]
    descriptor = FF_descriptor(GAFF2_mod(), polar=polar)
    settings = SPEC["stages"]["descriptors"][options["mode"]]
    smiles = [recipe["repeat"] for recipe in MATERIALS.values()]
    params, failed = descriptor.get_param_mp(smiles, mp=options["workers"],
                                              cyclic=settings["cyclic"], ignoreH=options["ignore_h"])
    channels = 10 if polar else 9
    if len(failed) or params.shape[:2] != (len(smiles), channels) or np.isinf(params).any():
        raise ValueError(f"Scaled parameter extraction failed: {failed.tolist()}")
    if tuple(descriptor.Step(np.array([-1.0, 0.0, 1.0]), 0.0, sigma=1.0)) != (0, 1, 1):
        raise ValueError("Step kernel boundary behavior did not match the documented interval.")
    summary, kernels, distributions, chains = [], [], [], []
    for name in MATERIALS:
        chain, _ = build_chain(dict(options, material=name))
        chains.append(chain)
        samples = descriptor.get_param_list(chain, ignoreH=options["ignore_h"])
        if len(samples) != channels or not all(np.isfinite(sample).all() for sample in samples):
            raise ValueError(f"Invalid unscaled parameters for {name}.")
        distributions.append([len(sample) for sample in samples])
        summary.append(descriptor.ff_summary_statistics(chain, ignoreH=options["ignore_h"]))
        kernels.append(descriptor.ff_kernel_mean(chain, nk=settings["centers"], kernel=descriptor.Step,
                                                  ignoreH=options["ignore_h"]))
    summary.append(descriptor.ff_summary_statistics(chains[:2], ratio=[1, 3], ignoreH=options["ignore_h"]))
    names = list(MATERIALS)
    ss = pd.DataFrame(summary, columns=descriptor.ffss_desc_names(), index=names + ["PE:PS = 1:3"])
    km = pd.DataFrame(kernels, columns=descriptor.ffkm_desc_names(nk=settings["centers"]), index=names)
    if not np.isfinite(km.to_numpy()).all() or not np.isfinite(ss.to_numpy()).any(axis=1).all():
        raise ValueError("No usable summary feature row or nonfinite kernel descriptor.")
    counts = pd.DataFrame(distributions, columns=[f"channel_{i}" for i in range(channels)])
    counts["material"] = names
    outputs = run/"analyze"
    roles = {"statistics": outputs/"summary.csv", "kernel": outputs/"step_kernel.csv",
             "parameter_counts": outputs/"parameter_counts.csv", "settings": outputs/"descriptors.json"}
    ss.to_csv(roles["statistics"])
    km.to_csv(roles["kernel"])
    counts.to_csv(roles["parameter_counts"], index=False)
    roles["plot"] = write_plot(counts, "material", ["channel_0", "channel_1"], outputs/"counts.png",
                               "Unscaled parameter samples", f"{options['mode']} mass and charge channels")
    record_json(roles["settings"], dict(polar=polar, channels=channels, scaled_oligomer_length=settings["cyclic"],
                                         centers=settings["centers"], ignoreH=options["ignore_h"],
                                         mixture_weights=[1, 3], padded_values=int(np.isnan(params).sum()),
                                         nonfinite_summary_cells=int((~np.isfinite(ss.to_numpy())).sum())))
    return {"model": {"charge_method": "Gasteiger", "force_field": "GAFF2_mod"},
            "scope": "local descriptor features and parameter samples"}, roles


if __name__ == "__main__":
    raise SystemExit(main(SPEC, execute))
