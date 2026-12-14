"""Run diagnostics for known issues whose desired behavior is still undecided."""
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def dynamics_none():
    from radonpy.sim import md

    try:
        md.Dynamics(time_step=None)
    except AttributeError as exc:
        status = "REPRODUCED" if exc.name == "time_step" else "OTHER_ERROR"
        return status, str(exc)
    except Exception as exc:
        return "OTHER_ERROR", f"{type(exc).__name__}: {exc}"
    return "NOT_REPRODUCED", None


if __name__ == "__main__":
    status, detail = dynamics_none()
    print(json.dumps(dict(issue="KI-DYNAMICS-NONE", status=status, detail=detail)))
    raise SystemExit(int(status == "OTHER_ERROR"))
