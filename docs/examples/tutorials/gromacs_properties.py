"""Use matching GROMACS outputs for native SP rerun and Tg cooling."""

from glass_transition import PRODUCTION_TG, SHORT_TG, run_tg
from solubility_parameters import run_sp
from tutorial_common import SP_SAMPLE_CAP, main, runtime_options, specification

SPEC = specification("G02", __doc__, "PE", {
    "sp": {"smoke": {"analysis_init": 0, "intramolecular_sample_cap": SP_SAMPLE_CAP},
           "scientific": {"analysis_init": 2000, "intramolecular_sample_cap": SP_SAMPLE_CAP}},
    "tg": {"smoke": SHORT_TG, "scientific": PRODUCTION_TG},
}, backend="gromacs", inputs={name: {"smoke": "G01", "scientific": "G01"} for name in ("sp", "tg")},
    extra={**runtime_options("gromacs"), "analysis_init": dict(default=None, type=int),
           "analysis_last": dict(default=None, type=int)})


def execute(options, run, parent):
    if options["stage"] == "tg":
        return run_tg(options, run, parent, "gromacs")
    return run_sp(options, run, parent, "gromacs")


if __name__ == "__main__":
    raise SystemExit(main(SPEC, execute))
