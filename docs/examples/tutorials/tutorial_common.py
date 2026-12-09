"""Shared command-line, run artifact, and model utilities for the tutorials."""

import argparse
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile


MATERIALS = json.loads(Path(__file__).with_name("materials.json").read_text(encoding="utf-8"))
STATUS_PATH = Path(__file__).with_name("tutorial_status.json")
CAUTION = (
    "Full-length production calculations and quantitative scientific validation "
    "have not been performed for the scientific mode. Reference results are not yet available."
)
STANDARD = {"temperature_K": 300.0, "pressure_atm": 1.0, "atoms_per_chain": 1000,
            "chains": 10, "packing_density_g_cm3": 0.05}
SMOKE = {"temperature_K": 300.0, "pressure_atm": 1.0, "chains": 4,
         "packing_density_g_cm3": 0.035, "steps_per_stage": 100}
EQ_STAGES = [[50000, 50000, 50000], [50000, 100000, 50000], [50000, 100000, 50000],
             [50000, 100000, 5000], [5000, 10000, 5000], [5000, 10000, 5000],
             [5000, 10000, 800000]]
EQ_PRESSURE_RATIOS = [0.02, 0.60, 1.00, 0.50, 0.10, 0.01]
TG_WINDOWS = {"min_temp": 200.0, "interval_temp": 10.0, "cooling_rate": 8000}
TC_PROTOCOL = {"step": 5000000, "time_step": 0.2, "step_decomp": 500000, "rep": 3, "rep_other": 1}
SP_SAMPLE_CAP = 31
EQUILIBRIUM_STAGES = ("equilibrate", "additional")
_run_lineage = ContextVar("tutorial_lineage", default=None)


def specification(tutorial_id, title, material, stages, backend="none", inputs=None, extra=None):
    return dict(id=tutorial_id, title=title, material=material, stages=stages, backend=backend,
                inputs=inputs or {}, extra=extra or {})


def defaults(spec):
    result = dict(material=spec["material"], mode="smoke", stage=next(iter(spec["stages"])),
                  seed=2026, output_dir="runs", input_run=None)
    result.update({key: description["default"] for key, description in spec["extra"].items()})
    return result


def plan(spec, options):
    if options["mode"] not in ("smoke", "scientific") or options["material"] not in MATERIALS:
        raise ValueError("Select a supported mode and material.")
    if not 0 <= options["seed"] < 2**31:
        raise ValueError("Seed must be in [0, 2**31).")
    for key, low in (("omp", 1), ("mpi", 0), ("gpu", 0), ("memory", 1), ("analysis_init", 0)):
        if options.get(key) is not None and options[key] < low:
            raise ValueError(f"Invalid {key}: {options[key]}")
    if spec["backend"] == "gromacs" and options.get("gpu", 0) > 1:
        raise ValueError("GROMACS accepts at most one GPU through this adapter.")
    stage = options["stage"]
    if stage not in spec["stages"]:
        raise ValueError(f"Unknown stage {stage}.")
    inputs = spec["inputs"].get(stage, {})
    mode = options["mode"]
    stage_settings = spec["stages"][stage][mode]
    selected = {key: options[key] for key in spec["extra"]}
    backend = stage_settings.get("backend", spec["backend"])
    if backend == "none" and spec["backend"] == "psi4":
        selected = {key: value for key, value in selected.items() if key not in ("omp", "memory")}
    preview = dict(tutorial=spec["id"], stage=stage, mode=mode, material=options["material"],
                model=MATERIALS[options["material"]], backend=backend,
                requires=inputs.get(mode), supplied_input=bool(options["input_run"]),
                protocol=STANDARD if mode == "scientific" else SMOKE,
                settings=stage_settings, selected=selected,
                outputs=["run_manifest.json", "work/", "save/", "analyze/"])
    if spec["id"] == "A01" and options.get("resume_from"):
        preview["resume_requires"] = (
            "Single matching A01 scientific run, explicit --launch, old work/<DBID>, "
            "completed EQ checkpoint and verified native files."
        )
    if spec["id"] == "S06" and mode == "scientific" and stage == "index":
        preview["secondary_input"] = "Qualified S02/G01 density via --density-run"
    return preview


def show_validation(spec, options):
    if not STATUS_PATH.is_file():
        print(CAUTION)
        return
    entries = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    key = "/".join((spec["id"], options["stage"], options["mode"]))
    status = entries.get(key)
    if not status or status["material"] not in (options["material"], "all"):
        print("No validation or reference result is registered for this material and stage.")
        return
    print(f"Registered status for {status['material']}: execution={status['execution']}, "
          f"science={status['science']}, reference={status['reference']}.")
    if status["datasets"]:
        print("Reference datasets: " + ", ".join(status["datasets"]))
    if status["science"] == "NOT_RUN":
        print("Full-length production calculations and quantitative scientific validation have not been performed.")
    if status["reference"] == "NOT_AVAILABLE":
        print("Reference results are not yet available.")


def runtime_options(backend):
    return {
        "solver_path": dict(default=None, type=str, help="Override the external executable"),
        "omp": dict(default=1, type=int, help="Threads"),
        "mpi": dict(default=1 if backend == "lammps" else 0, type=int, help="MPI ranks"),
        "gpu": dict(default=0, type=int, help="GPU count"),
    }


def qm_options():
    return {"omp": dict(default=1, type=int, help="Psi4 threads"),
            "memory": dict(default=1000, type=int, help="Psi4 memory in MB")}


def main(spec, execute):
    parser = argparse.ArgumentParser(description=spec["title"])
    parser.add_argument("--material", choices=list(MATERIALS), default=spec["material"])
    parser.add_argument("--mode", choices=("smoke", "scientific"), default="smoke")
    parser.add_argument("--stage", choices=list(spec["stages"]), default=next(iter(spec["stages"])))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", default="runs")
    parser.add_argument("--input-run", help="Upstream run directory with run_manifest.json")
    for key, kwargs in spec["extra"].items():
        parser.add_argument("--" + key.replace("_", "-"), **kwargs)
    parser.add_argument("--dry-run", action="store_true", help="Show the plan without running it")
    options = vars(parser.parse_args())
    try:
        preview = plan(spec, options)
        if options.pop("dry_run"):
            show_validation(spec, options)
            print(json.dumps(preview, indent=2))
        else:
            print(run_lesson(spec, options, execute))
    except Exception as error:
        print(f"{spec['id']}: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


def checksum(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def safe_file(root, value):
    relative = Path(value)
    target = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not target.is_relative_to(root.resolve()):
        raise ValueError(f"Invalid artifact path: {value}")
    if not target.is_file() or target.stat().st_size == 0:
        raise ValueError(f"Missing or empty artifact: {value}")
    return target


def radonpy_source_identity():
    import radonpy

    src = Path(radonpy.__file__).resolve().parent
    digest = hashlib.sha256()
    for module in sorted(src.rglob("*.py")):
        digest.update(module.relative_to(src).as_posix().encode())
        digest.update(bytes.fromhex(checksum(module)))
    return dict(version=radonpy.__version__, source_sha256=digest.hexdigest())


def positive(value, name):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be a finite positive number.")
    return value


def parent_run(options, need, allow_extra=False, *, stages=None, backend=None, roles=()):
    if not options["input_run"]:
        if need:
            raise ValueError(f"Provide --input-run from {need}. See the tutorial for the upstream command.")
        return None
    if not need and not allow_extra:
        raise ValueError("This stage does not take --input-run.")
    root = Path(options["input_run"]).expanduser().resolve()
    source = safe_file(root, "run_manifest.json")
    data = json.loads(source.read_text(encoding="utf-8"))
    if (type(data["schema_version"]) is not int or data["schema_version"] != 1 or data["status"] != "complete"
            or data["material"] != options["material"] or data["mode"] != options["mode"]):
        raise ValueError("Upstream run must be complete and match the selected material and mode.")
    if need and data["tutorial_id"] not in need.split("/"):
        raise ValueError(f"This stage accepts an upstream run from {need}.")
    if options["mode"] == "scientific" and data["model"]["charge_method"] != "RESP":
        raise ValueError("Scientific reuse requires a RESP model.")
    identity = options.get("_radonpy") or radonpy_source_identity()
    if data.get("radonpy") != identity:
        raise ValueError("The parent was generated by a different RadonPy source or version.")
    if stages is not None and data.get("stage") not in stages:
        raise ValueError(f"Upstream stage must be one of {', '.join(stages)}.")
    if backend is not None and data.get("settings", {}).get("backend") != backend:
        raise ValueError(f"Upstream backend must be {backend}.")
    for role in roles:
        artifact((root, data), role)
    return root, data


def artifact(parent, role):
    root, data = parent
    matches = [item for item in data["artifacts"] if item["role"] == role]
    if len(matches) != 1:
        raise ValueError(f"Upstream run lacks a unique {role} artifact. Run the required production stage.")
    item = matches[0]
    path = safe_file(root, item["path"])
    if path.stat().st_size != item["size"] or checksum(path) != item["sha256"]:
        raise ValueError(f"Upstream {role} checksum does not match its manifest.")
    entries = _run_lineage.get()
    if entries is not None:
        entry = dict(tutorial_id=data["tutorial_id"], run_id=data["run_id"], stage=data["stage"],
                     manifest_sha256=checksum(safe_file(root, "run_manifest.json")),
                     artifact_role=role, artifact_sha256=item["sha256"], radonpy=data["radonpy"])
        if entry not in entries:
            entries.append(entry)
    return path


@contextmanager
def in_directory(path):
    old = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def record_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_lesson(spec, options, execute):
    preview = plan(spec, options)
    if options["mode"] == "scientific":
        show_validation(spec, options)
    options = dict(options, _radonpy=radonpy_source_identity())
    stages = None
    if preview["requires"] == "S01":
        stages = ("resp",)
    elif preview["requires"] == "S06":
        stages = ("static",)
    upstream = parent_run(options, preview["requires"], allow_extra=bool(options.get("allow_parent")), stages=stages)
    for key in ("solver_path", "automd_dir", "density_run", "resume_dir", "optical_run", "resume_from"):
        value = options.get(key)
        if value and key == "resume_from":
            options[key] = str(Path(value).expanduser().absolute())
        elif value and (key != "solver_path" or Path(value).parent != Path(".")):
            options[key] = str(Path(value).expanduser().resolve())
    base = Path(options["output_dir"]).expanduser().resolve() / options["material"] / options["mode"]
    base.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=spec["id"] + "-" + options["stage"] + "-", dir=base))
    for subdir in ("work", "save", "analyze"):
        (run / subdir).mkdir()
    preview["selected"] = {key: Path(value).name if isinstance(value, str) and ("/" in value or "\\" in value)
                           else value for key, value in preview["selected"].items()}
    manifest = dict(schema_version=1, tutorial_id=spec["id"], run_id=run.name,
                    material=options["material"], mode=options["mode"], stage=options["stage"],
                    created_at=datetime.now(timezone.utc).isoformat(), status="running",
                    seed=options["seed"], settings=preview, model=dict(MATERIALS[options["material"]]),
                    parent=None, artifacts=[], lineage=[], radonpy=options["_radonpy"])
    if upstream:
        manifest["parent"] = dict(run_id=upstream[1]["run_id"],
                                  manifest_sha256=checksum(upstream[0] / "run_manifest.json"))
    path = run / "run_manifest.json"
    record_json(path, manifest)
    token = _run_lineage.set(manifest["lineage"])
    try:
        with in_directory(run / "work"):
            import numpy as np
            from rdkit import Chem, rdBase
            from rdkit.Chem import rdMolInterchange
            # RadonPy's native adapters access this RDKit extension on Chem.
            # A fresh Jupyter kernel may import it without binding the attribute.
            Chem.rdMolInterchange = rdMolInterchange
            random.seed(options["seed"])
            np.random.seed(options["seed"])
            rdBase.SeedRandomNumberGenerator(options["seed"])
            details, roles = execute(options, run, upstream)
        for role, value in roles.items():
            rel = Path(value).resolve().relative_to(run).as_posix()
            file = safe_file(run, rel)
            manifest["artifacts"].append(dict(path=rel, role=role, size=file.stat().st_size,
                                              sha256=checksum(file)))
        manifest["model"].update(details.pop("model", {}))
        manifest["diagnostics"] = details
        manifest["status"] = "complete"
    except (Exception, KeyboardInterrupt) as error:
        if spec["id"] == "A01" and (batch := run / "analyze" / "batch.json").is_file():
            manifest["artifacts"].append(dict(path="analyze/batch.json", role="batch",
                                              size=batch.stat().st_size, sha256=checksum(batch)))
        manifest.update(status="failed", error_type=type(error).__name__,
                        error=str(error).replace(str(run), "<run>"))
        raise
    finally:
        _run_lineage.reset(token)
        record_json(path, manifest)
    return path


def show_summary(path):
    """Read the local manifest and display its actual diagnostic, not reference values."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    print(json.dumps({"status": data["status"], "artifacts": data["artifacts"],
                      "diagnostics": data.get("diagnostics")}, indent=2))
    try:
        from IPython.display import Image, display
    except ImportError:
        return
    for entry in data["artifacts"]:
        if entry["role"] in ("plot", "structure_image"):
            display(Image(filename=str(safe_file(Path(path).parent, entry["path"]))))


def load_run_output(result, role):
    if result is None:
        print("Run the selected stage first to inspect its local output.")
        return None
    path = Path(result)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["status"] != "complete" or not any(item["role"] == role for item in manifest["artifacts"]):
        print(f"No {role} artifact for this stage.")
        return None
    return artifact((path.parent, manifest), role)


def inspect_output(result, role):
    """Show a short excerpt from a verified output of this run."""
    path = load_run_output(result, role)
    if path is None:
        return
    if path.suffix == ".csv":
        import csv
        from itertools import islice
        with path.open(encoding="utf-8", newline="") as stream:
            for row in islice(csv.reader(stream), 6):
                print(row)
    elif path.suffix == ".json":
        print(path.read_text(encoding="utf-8")[:2000])


def show_molecule_3d(result, role, max_atoms=2000):
    """Display saved coordinates locally through the notebook's optional viewer."""
    path = load_run_output(result, role)
    if path is None:
        return
    model = read_molecule(path)
    if model.GetNumAtoms() > max_atoms:
        print(f"Viewer atom limit is {max_atoms}. Increase max_atoms explicitly to view this model.")
        return
    try:
        import py3Dmol
    except ModuleNotFoundError as error:
        if error.name != "py3Dmol":
            raise
        print("Optional viewer: install py3dmol in the current notebook kernel environment.")
        return
    from rdkit import Chem

    print("Saved coordinates. Periodic images and box outlines are omitted; chains may cross box faces.")
    viewer = py3Dmol.view(width=640, height=420)
    viewer.addModel(Chem.MolToMolBlock(model, forceV3000=model.GetNumAtoms() > 999
                                     or model.GetNumBonds() > 999), "sdf")
    viewer.setStyle({"stick": {"radius": 0.12}})
    viewer.zoomTo()
    return viewer.show()


def molecule(smiles):
    import rdkit.Chem.EnumerateStereoisomers
    from radonpy.core import utils
    model = utils.mol_from_smiles(smiles)
    if model is None or model.GetNumConformers() == 0:
        raise ValueError(f"Cannot build 3D structure for {smiles}.")
    return model


def validate_model(model, fragments=None, periodic=False):
    import numpy as np
    from rdkit import Chem
    if model is None:
        raise ValueError("Model generation failed.")
    ids = Chem.GetMolFrags(model)
    if fragments is not None and len(ids) != fragments:
        raise ValueError(f"Expected {fragments} connected molecules, got {len(ids)}.")
    if not np.isfinite(model.GetConformer().GetPositions()).all():
        raise ValueError("Coordinates must be finite.")
    for atom in model.GetAtoms():
        if atom.GetAtomicNum() == 0 or (atom.GetAtomicNum() == 1 and atom.GetIsotope()):
            raise ValueError("Unconsumed attachment point in final model.")
        if not atom.HasProp("ff_type") or not all(
            atom.HasProp(key) and math.isfinite(atom.GetDoubleProp(key))
            for key in ("AtomicCharge", "ff_sigma", "ff_epsilon")
        ):
            raise ValueError("Missing or nonfinite force-field data.")
    if periodic:
        edges = [model.cell.dx, model.cell.dy, model.cell.dz]
        if not all(math.isfinite(edge) and edge > 0 for edge in edges):
            raise ValueError("Invalid periodic box.")
    return ids


def write_molecule(model, filename):
    from rdkit import Chem
    from rdkit.Chem import rdMolInterchange
    from radonpy.core import utils
    Chem.rdMolInterchange = rdMolInterchange
    utils.MolToJSON(model, str(filename))
    return filename


def read_molecule(filename):
    from rdkit import Chem
    from rdkit.Chem import rdMolInterchange
    from radonpy.core import utils
    Chem.rdMolInterchange = rdMolInterchange
    mol = utils.JSONToMol(str(filename))
    if mol is None or not mol.GetNumConformers():
        raise ValueError("Molecule JSON lacks a usable conformation.")
    return mol


def assign_force_field(model, charge):
    from radonpy.core import calc
    from radonpy.ff.gaff2_mod import GAFF2_mod
    if not GAFF2_mod().ff_assign(model):
        raise ValueError("GAFF2_mod parameter assignment failed.")
    if charge == "Gasteiger":
        calc.assign_charges(model, charge="gasteiger", opt=False)
    validate_model(model, fragments=1)
    return model


def build_chain(options, upstream=None, tacticity="atactic"):
    from radonpy.core import poly
    recipe = MATERIALS[options["material"]]
    if upstream:
        unit = read_molecule(artifact(upstream, "repeat"))
        end = read_molecule(artifact(upstream, "terminus"))
    else:
        unit = molecule(recipe["repeat"])
        end = molecule(recipe["terminus"])
    dp = recipe["smoke_dp"]
    if options["mode"] == "scientific":
        dp = poly.calc_n_from_num_atoms(unit, STANDARD["atoms_per_chain"], terminal1=end, terminal2=end)
    model = poly.polymerize_rw(unit, int(dp), ter1=end, ter2=end, tacticity=tacticity,
                               rollback=2, dist_min=0.55 if options["mode"] == "smoke" else 0.7,
                               rollback_shaking=False, retry_opt_step=0)
    return assign_force_field(model, "RESP" if upstream else "Gasteiger"), int(dp)


def make_cell(options, upstream=None):
    from radonpy.core import poly
    chain, dp = build_chain(options, upstream)
    conditions = STANDARD if options["mode"] == "scientific" else SMOKE
    cell = poly.amorphous_cell(chain, conditions["chains"],
                              density=conditions["packing_density_g_cm3"], mp=0)
    validate_model(cell, conditions["chains"], periodic=True)
    return cell, {"dp": dp, "chains": conditions["chains"], "force_field": "GAFF2_mod",
                  "charge_method": "RESP" if upstream else "Gasteiger",
                  "tacticity": "atactic" if MATERIALS[options["material"]]["stereochemistry"] else None,
                  "molecular_composition": {options["material"]: conditions["chains"]}}


def state_from(parent, require_quality=True, backend=None, *, oriented=False):
    info = parent[1]
    accepted = dict(S02="lammps", G01="gromacs")
    eligible = (info.get("tutorial_id") == "S08" and info.get("stage") == "deform"
                and info["settings"]["backend"] == "lammps") if oriented else (
        info.get("stage") in EQUILIBRIUM_STAGES
        and accepted.get(info.get("tutorial_id")) == info["settings"]["backend"])
    if not eligible:
        raise ValueError("A saved equilibrium or additional relaxation state is required.")
    if backend is not None and info["settings"]["backend"] != backend:
        raise ValueError(f"The input requires {backend} production output.")
    if require_quality and info["mode"] == "scientific" and info["diagnostics"].get("check_eq") is not True:
        raise ValueError("Upstream production failed its equilibration gate; run additional relaxation.")
    mol = read_molecule(artifact(parent, "cell"))
    validate_model(mol, periodic=True)
    return mol


def engine_args(options):
    return {key: options[key] for key in ("omp", "mpi", "gpu")}


def finite_table(frame, columns, min_rows=2):
    import numpy as np
    selected = frame.loc[:, columns]
    if len(selected) < min_rows or not np.isfinite(selected.to_numpy(dtype=float)).all():
        raise ValueError(f"Insufficient or non-finite records for {', '.join(columns)}.")
    return selected


def write_plot(frame, x, y, destination, y_label, title, x_label=None):
    from matplotlib import pyplot
    fig, ax = pyplot.subplots(layout="constrained")
    for name in y:
        ax.plot(frame[x], frame[name], marker=".", label=name)
    ax.set(xlabel=x_label or x, ylabel=y_label, title=title)
    if len(y) > 1:
        ax.legend()
    fig.savefig(destination, dpi=130)
    pyplot.close(fig)
    return destination


def draw_molecule(model, filename):
    from rdkit import Chem
    from rdkit.Chem import Draw
    drawing = Chem.RemoveHs(model)
    drawing.RemoveAllConformers()
    Draw.MolToFile(drawing, str(filename), size=(520, 300))
    return filename
