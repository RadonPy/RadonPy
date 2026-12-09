"""Check tutorial sources, execution claims, and generated downloads."""

import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

from check_api_inventory import load_pages, reachable_pages
from check_guides import DOWNLOAD, fenced
from qa_paths import ARTIFACT_CONTRACT, BACKEND_MATRIX, ENVIRONMENT_MATRIX, PROTOCOLS, QA, TUTORIAL_MATRIX

CATALOG = {
    "B03": ("beginner", "polymer_architectures", ("chains",)),
    "B04": ("beginner", "mixtures_and_solutions", ("pack",)),
    "S01": ("scientific", "qm_preparation", ("resp",)),
    "S02": ("scientific", "equilibration", ("equilibrate", "additional", "properties")),
    "S03": ("scientific", "thermal_conductivity", ("mp", "decomposition", "langevin", "gk")),
    "S04": ("scientific", "glass_transition", ("tg",)),
    "S05": ("scientific", "solubility_parameters", ("rerun",)),
    "S06": ("scientific", "optical_properties", ("index", "static", "single-point", "sos", "abbe")),
    "S07": ("scientific", "dielectric_response", ("static", "field")),
    "S08": ("scientific", "oriented_structures", ("deform", "follow-up")),
    "G01": ("gromacs", "gromacs_equilibration", ("equilibrate", "additional", "properties", "resume")),
    "G02": ("gromacs", "gromacs_properties", ("sp", "tg")),
    "I01": ("applications", "forcefield_descriptors", ("descriptors",)),
    "A01": ("applications", "automated_workflows", ("batch",)),
}
HEADERS = ("tutorial_id substage material backend mode page script notebook entry_point "
           "implementation_status static_status execution_status scientific_status "
           "reference_status coverage evidence limitation followup scientific_evidence reference_dataset_ids").split()
STATES = {
    "implementation_status": {"COMPLETE", "INCOMPLETE", "NOT_APPLICABLE"},
    "static_status": {"PASS", "FAIL", "NOT_RUN", "NOT_APPLICABLE"},
    "execution_status": {"PASS", "PARTIAL", "FAIL", "BLOCKED", "NOT_RUN", "NOT_APPLICABLE"},
    "scientific_status": {"PASS", "PARTIAL", "FAIL", "BLOCKED", "NOT_RUN", "NOT_APPLICABLE"},
    "reference_status": {"AVAILABLE", "NOT_AVAILABLE", "NOT_APPLICABLE"},
}
ROOT_PAGES = {"index", "workflow", "reference_results", "beginner/index", "scientific/index",
              "gromacs/index", "applications/index"}
SOURCE = Path("docs/source/tutorials")
EXAMPLES = Path("docs/examples/tutorials")
SHARED = {"tutorial_common.py", "materials.json", "tutorial_status.json"}
SCIENCE_NOTE = "Full-length production calculations and quantitative scientific validation have not been performed."
REFERENCE_NOTE = "Reference results are not yet available."

GUIDE_FIELDS = {
    BACKEND_MATRIX: ("feature backend implementation_status conditions validation_status "
                     "source_locator test_evidence notes").split(),
    PROTOCOLS: ("stage parameter library_default automd_value guide_recommendation unit "
                "source_locator applicability verification_status notes").split(),
    ENVIRONMENT_MATRIX: ("environment_id os python radonpy_version radonpy_source component "
                         "version build_features install_check smoke_check test_scope evidence notes").split(),
}


def csv_rows(path, fields, keys):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != fields:
            raise ValueError(f"Invalid headers: {path}")
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Missing rows or malformed columns: {path}")
    identifiers = [tuple(row[key] for key in keys) for row in rows]
    if len(set(identifiers)) != len(rows) or any(not all(key) for key in identifiers):
        raise ValueError(f"Duplicate or empty key: {path}")
    return rows


def status_summary(rows):
    smoke = [row for row in rows if row["mode"] == "smoke"]
    return "; ".join(f"{row['substage']} ({row['material']}): {row['execution_status']}" for row in smoke)


def stage_statuses(rows):
    return {"/".join((row["tutorial_id"], row["substage"], row["mode"])): {
        "material": row["material"],
        "execution": row["execution_status"],
        "science": row["scientific_status"],
        "reference": row["reference_status"],
        "datasets": row["reference_dataset_ids"].split(),
    } for row in rows}


def validation_notes(rows):
    science_active = any(row["scientific_status"] not in {"NOT_RUN", "NOT_APPLICABLE"} for row in rows)
    ref_active = any(row["reference_status"] == "AVAILABLE" for row in rows)
    notes = [] if science_active else [SCIENCE_NOTE]
    if not ref_active:
        notes.append(REFERENCE_NOTE)
    values = stage_statuses(rows)
    for mode in ("smoke", "scientific"):
        status = []
        for key, value in values.items():
            _, stage, actual_mode = key.split("/")
            if mode == actual_mode:
                item = (f"{stage} ({value['material']}): execution={value['execution']}, "
                        f"science={value['science']}, reference={value['reference']}")
                if value["datasets"]:
                    item += " [" + ", ".join(value["datasets"]) + "]"
                status.append(item)
        notes.append(f"{mode.capitalize()} validation: " + "; ".join(status) + ".")
    return notes


def below(root, name):
    relative = Path(name)
    path = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path is outside the dataset or source: {name}")
    return path


def evidence_for(root, row):
    status = row["execution_status"]
    if status in {"PARTIAL", "FAIL", "BLOCKED"} and not row["limitation"].strip():
        raise ValueError(f"Missing execution limitation for {row['tutorial_id']}/{row['substage']}")
    if status not in {"PASS", "PARTIAL", "FAIL"}:
        return
    path, sep, key = row["evidence"].partition("#")
    if not sep or not key or not path.startswith("evidence/") or not path.endswith(".json") or not row["coverage"].strip():
        raise ValueError(f"Missing execution evidence for {row['tutorial_id']}/{row['substage']}")
    records = json.loads(below(root / QA, path).read_text(encoding="utf-8"))
    if not isinstance(records, dict) or key not in records:
        raise ValueError(f"Missing execution evidence key: {path}#{key}")
    data = records[key]
    if not isinstance(data, dict):
        raise ValueError(f"Invalid execution evidence record: {path}#{key}")
    fields = ("tutorial_id", "substage", "material", "mode", "backend")
    elapsed = data.get("elapsed_seconds")
    if (not isinstance(data.get("command"), str) or not data["command"].strip()
            or type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0
            or type(data.get("exit_code")) is not int
            or any(data.get(field) != row[field] for field in fields)
            or (status in {"PASS", "PARTIAL"}) != (data["exit_code"] == 0)):
        raise ValueError(f"Execution evidence does not match registered status: {path}#{key}")


def verified_file(root, entry, max_size=10 * 1024 * 1024):
    path = below(root, entry["path"])
    candidate = root / entry["path"]
    while candidate != root:
        if candidate.is_symlink() or getattr(candidate, "is_junction", lambda: False)():
            raise ValueError("Symbolic links are forbidden in validation files.")
        candidate = candidate.parent
    size = path.stat().st_size
    if (type(entry["size"]) is not int or not 0 < size <= max_size
            or size != entry["size"] or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]):
        raise ValueError("Evidence or reference artifact hash or size mismatch.")
    return path


def valid_identity(identity):
    return (isinstance(identity, dict) and isinstance(identity.get("version"), str) and bool(identity["version"])
            and isinstance(identity.get("source_sha256"), str)
            and re.fullmatch(r"[0-9a-f]{64}", identity["source_sha256"]) is not None)


def valid_engine(engine, expected=None):
    return (isinstance(engine, dict) and all(isinstance(engine.get(key), str) and engine[key].strip()
                                            for key in ("name", "version", "build"))
            and (expected in (None, "automd") or engine["name"] == expected))


def science_for(root, row):
    status = row["scientific_status"]
    name = row["scientific_evidence"]
    if status in {"NOT_RUN", "NOT_APPLICABLE"}:
        if name:
            raise ValueError("Unvalidated stages cannot claim scientific evidence.")
        return None
    if not name.startswith("evidence/scientific/") or not name.endswith(".json"):
        raise ValueError("Missing dedicated scientific evidence.")
    base = root / QA
    path = below(base, name)
    if path.is_symlink():
        raise ValueError("Scientific evidence must be a local file.")
    data = json.loads(path.read_text(encoding="utf-8"))
    same = ("tutorial_id", "substage", "material", "mode")
    if (data.get("schema_version") != 1 or data.get("kind") != "scientific_validation"
            or any(data.get(key) != row[key] for key in same)
            or row["mode"] != "scientific" or data.get("status") != status
            or not valid_identity(data.get("radonpy")) or not valid_engine(data.get("engine"), row["backend"])):
        raise ValueError("Scientific evidence identity or scope mismatch.")
    if status == "BLOCKED":
        if not data.get("reason"):
            raise ValueError("Blocked scientific evidence requires a reason.")
        return data
    run = data.get("execution", {})
    if (run.get("kind") != "production" or run.get("dry_run") is not False
            or type(run.get("exit_code")) is not int or not run.get("run_id")
            or run.get("radonpy") != data["radonpy"]):
        raise ValueError("Scientific evidence requires an actual production run with the same source.")
    proof_root = base / "evidence/scientific"
    try:
        proof_path = verified_file(proof_root, run["manifest"])
        proof = json.loads(proof_path.read_text(encoding="utf-8"))
    except (KeyError, TypeError) as error:
        raise ValueError("Scientific execution requires a verified run manifest.") from error
    if (proof.get("schema_version") != 1 or proof.get("run_id") != run["run_id"]
            or proof.get("tutorial_id") != row["tutorial_id"] or proof.get("stage") != row["substage"]
            or proof.get("mode") != "scientific" or proof.get("material") != row["material"]
            or proof.get("radonpy") != run["radonpy"] or proof.get("status") not in ("complete", "failed")
            or proof.get("settings", {}).get("backend") != row["backend"]
            or (proof["status"] == "complete") != (run["exit_code"] == 0)):
        raise ValueError("Measured scientific run manifest does not match the evidence.")
    for key in ("conditions", "analysis_window", "method", "limitations", "review"):
        if not data.get(key):
            raise ValueError(f"Scientific evidence lacks {key}.")
    metrics = data.get("quality", [])
    if not metrics or any(type(item.get("passed")) is not bool or not item.get("criterion")
                          or item.get("observed") is None or not item.get("artifact") for item in metrics):
        raise ValueError("Scientific evidence lacks measured quality criteria.")
    artifacts = data.get("files", [])
    registered = {entry["path"] for entry in artifacts}
    if len(registered) != len(artifacts) or any(item["artifact"] not in registered for item in metrics):
        raise ValueError("Scientific quality criteria require registered primary measurements.")
    for item in artifacts:
        verified_file(proof_root, item)
    if status == "PASS" and (run["exit_code"] != 0 or row["execution_status"] != "PASS"
                             or data["review"].get("decision") != "accepted"
                             or not all(item["passed"] for item in metrics)):
        raise ValueError("Scientific PASS requires successful execution, accepted review and passing criteria.")
    if status in {"PARTIAL", "FAIL"} and not data.get("unmet"):
        raise ValueError("Partial or failed scientific evidence must describe unmet criteria.")
    return data


def check_dataset_rows(root, rows, datasets):
    linked = set()

    for row in rows:
        ids = row["reference_dataset_ids"].split()

        if (
            len(ids) != len(set(ids))
            or (row["reference_status"] == "AVAILABLE") != bool(ids)
        ):
            raise ValueError(
                "Reference status requires a unique list of dataset IDs."
            )

        science = science_for(root, row)

        for key in ids:
            entry = datasets.get(key)

            if (
                not entry
                or row["mode"] != "scientific"
                or row["tutorial_id"] not in entry["tutorial_ids"]
                or entry["stage"] != row["substage"]
                or entry["material"] != row["material"]
                or not valid_engine(entry["engine"], row["backend"])
            ):
                raise ValueError(
                    f"Dataset {key} does not match the registered "
                    "stage, material or backend."
                )

            if science and entry["radonpy"] != science["radonpy"]:
                raise ValueError(
                    f"Dataset {key} and scientific evidence "
                    "use different sources."
                )

            # A validated reference dataset must be supported
            # by matching scientific evidence.
            if entry["scientific_validation"] == "PASS":

                if (
                    row["scientific_status"] != "PASS"
                    or science is None
                    or entry["execution_validation"] != "PASS"
                ):
                    raise ValueError(
                        f"Dataset {key}: scientific PASS requires "
                        "matching successful scientific evidence."
                    )

                if entry["run_id"] != science["execution"]["run_id"]:
                    raise ValueError(
                        f"Dataset {key} and scientific evidence "
                        "use different runs."
                    )

                if any(
                    entry["engine"][field] != science["engine"][field]
                    for field in ("name", "version", "build")
                ):
                    raise ValueError(
                        f"Dataset {key} and scientific evidence "
                        "use different engines."
                    )

            linked.add(key)

    if linked != set(datasets):
        raise ValueError(
            "A dataset lacks a matching reference status row."
        )


def verify_matrix(root):
    rows = csv_rows(root / TUTORIAL_MATRIX, HEADERS, HEADERS[:5])
    for row in rows:
        key = row["tutorial_id"]
        if key not in CATALOG:
            raise ValueError(f"Unregistered tutorial: {key}")
        group, stem, stages = CATALOG[key]
        if (row["substage"] not in stages or row["mode"] not in {"smoke", "scientific"}
                or row["material"] not in {"PE", "PS", "PMMA", "all"}
                or row["backend"] not in {"none", "lammps", "gromacs", "psi4", "automd"}):
            raise ValueError(f"Invalid stage, backend, mode or material: {key}")
        paths = [str(SOURCE / group / (stem + ".md")).replace("\\", "/"),
                 (EXAMPLES / (stem + ".py")).as_posix(), (EXAMPLES / (stem + ".ipynb")).as_posix(),
                 "execute"]
        if [row[name] for name in ("page", "script", "notebook", "entry_point")] != paths:
            raise ValueError(f"Invalid registered paths: {key}")
        for axis, allowed in STATES.items():
            if row[axis] not in allowed:
                raise ValueError(f"Invalid {axis}: {key}")
        science_for(root, row)
        evidence_for(root, row)
    required = {(key, stage, mode) for key, (_, _, stages) in CATALOG.items()
                for stage in stages for mode in ("smoke", "scientific")}
    if {(row["tutorial_id"], row["substage"], row["mode"]) for row in rows} != required:
        raise ValueError("A tutorial stage or mode is missing from the matrix.")
    return rows


def parse_python(text, filename):
    return ast.parse(text, filename=str(filename), feature_version=(3, 9))


def check_notebook(path, stem, status, notes):
    nb = json.loads(path.read_text(encoding="utf-8"))
    if nb["nbformat"] != 4 or nb["cells"][0]["cell_type"] != "markdown":
        raise ValueError(f"Invalid introductory notebook cells: {path}")
    intro = "".join(nb["cells"][0]["source"])
    if (not all(text in intro for text in (*notes, status, "Tested environment", "Tested scope"))
            or any((note in intro) != (note in notes) for note in (SCIENCE_NOTE, REFERENCE_NOTE))):
        raise ValueError(f"Notebook status is out of sync: {path}")
    calls = set()
    imports = set()
    defaults_used = False
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        if cell["outputs"] or cell["execution_count"] is not None:
            raise ValueError(f"Notebook output must be cleared: {path}")
        tree = parse_python("".join(cell["source"]), path)
        if cell.get("id") == "settings":
            expected_flags = {"execute_now": stem in {"polymer_architectures", "mixtures_and_solutions",
                                                      "forcefield_descriptors"}, "allow_scientific": False}
            flags = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                     if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id in expected_flags}
            if flags != expected_flags:
                raise ValueError(f"Notebook opt-in defaults changed: {path}")
        if cell.get("id") == "viewer":
            if not tree.body or ast.unparse(tree.body[0]) != "show_3d = False":
                raise ValueError(f"Notebook viewer must be optional: {path}")
        if cell.get("id") == "run-example":
            safety = [node for node in tree.body if isinstance(node, ast.If)]
            if (len(safety) != 1 or ast.unparse(safety[0].test)
                    != "execute_now and (options['mode'] == 'smoke' or allow_scientific)"):
                raise ValueError(f"Notebook execution must respect the scientific opt-in: {path}")
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imports.update((node.module, name.name) for name in node.names)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                calls.add(node.func.id)
                if node.func.id == "defaults" and len(node.args) == 1 and isinstance(node.args[0], ast.Name):
                    defaults_used |= node.args[0].id == "SPEC"
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
                raise ValueError(f"Notebook initial options must use the script defaults: {path}")
    expected = {(stem, "SPEC"), (stem, "execute"),
                *(("tutorial_common", name) for name in ("defaults", "plan", "run_lesson", "show_summary"))}
    if not defaults_used or not expected <= imports or not {"plan", "run_lesson", "show_summary"} <= calls:
        raise ValueError(f"Notebook does not use the matching staged script: {path}")


def check_files(root, rows):
    root = root.resolve()
    expected = set(ROOT_PAGES)
    for key, (group, stem, stages) in CATALOG.items():
        name = f"{group}/{stem}"
        expected.add(name)
        page = root / SOURCE / (name + ".md")
        script = root / EXAMPLES / (stem + ".py")
        notebook = root / EXAMPLES / (stem + ".ipynb")
        content = page.read_text(encoding="utf-8")
        subset = [r for r in rows if r["tutorial_id"] == key]
        status = status_summary(subset)
        notes = validation_notes(subset)
        block = content.partition("<!-- status-start -->")[2].partition("<!-- status-end -->")[0]
        if not all(text in block for text in (*notes[-2:], status, "Tested environment", "Tested scope")) or any(
                (note in content) != (note in notes) for note in (SCIENCE_NOTE, REFERENCE_NOTE)):
            raise ValueError(f"Page status is out of sync: {page}")
        downloads = {(page.parent / name).resolve() for name in DOWNLOAD.findall(content)}
        if not all(path.is_file() and path.is_relative_to(root) for path in downloads):
            raise ValueError(f"Missing or unsafe download: {page}")
        parsed = parse_python(script.read_text(encoding="utf-8"), script)
        imported_scripts = {f"{node.module}.py" for node in ast.walk(parsed)
                            if isinstance(node, ast.ImportFrom) and node.module
                            and (root / EXAMPLES / f"{node.module}.py").is_file()}
        needed = {script, notebook, *((root / EXAMPLES / file) for file in SHARED | imported_scripts)}
        if not needed <= downloads:
            raise ValueError(f"Missing script, Notebook, or helper download: {page}")
        includes = {(page.parent / label.removeprefix("{literalinclude} ")).resolve()
                    for label, _ in fenced(content) if label.startswith("{literalinclude} ")}
        if script not in includes:
            raise ValueError(f"Script is missing from literalinclude: {page}")
        check_notebook(notebook, stem, status, notes)
        if not any(isinstance(node, ast.FunctionDef) and node.name == "execute" for node in parsed.body):
            raise ValueError(f"Missing executable entry point: {script}")
    actual_pages = {p.relative_to(root / SOURCE).as_posix().removesuffix(".md")
                    for p in (root / SOURCE).rglob("*.md")}
    actual_examples = {p.name for p in (root / EXAMPLES).iterdir() if p.suffix in {".py", ".ipynb"}}
    expected_examples = {"tutorial_common.py"} | {stem + ext for _, stem, _ in CATALOG.values()
                                                   for ext in (".py", ".ipynb")}
    if actual_pages != expected or actual_examples != expected_examples:
        raise ValueError("Unregistered or missing tutorial sources.")
    parse_python((root / EXAMPLES / "tutorial_common.py").read_text(encoding="utf-8"), "tutorial_common.py")
    state = json.loads((root / EXAMPLES / "tutorial_status.json").read_text(encoding="utf-8"))
    if state != stage_statuses(rows):
        raise ValueError("Downloadable CLI validation status is out of sync.")
    return expected


def check_reference(root):
    base = root.resolve() / "docs/examples/reference_data"
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    if set(manifest) != {"schema_version", "datasets"} or manifest["schema_version"] != 1 or not isinstance(manifest["datasets"], list):
        raise ValueError("Invalid reference manifest or schema.")
    permitted = {"property_table": {".csv"}, "convergence_table": {".csv"},
                 "analysis_plot": {".png"}, "diagnostic_text": {".txt"}, "optional_molecule_json": {".json"}}
    registered = {base / "README.md", base / "manifest.json"}
    datasets = {}
    metadata = set("dataset_id material model tutorial_ids stage run_id lineage generated_at radonpy engine "
                   "runtime conditions units analysis_window execution_validation scientific_validation "
                   "diagnostics provenance license files".split())
    for dataset in manifest["datasets"]:
        if (not metadata <= dataset.keys() or dataset["dataset_id"] in datasets or not dataset["files"]
                or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", dataset["dataset_id"])
                or not valid_identity(dataset["radonpy"]) or not valid_engine(dataset["engine"])
                or not isinstance(dataset["tutorial_ids"], list) or not dataset["tutorial_ids"]
                or any(key not in CATALOG or dataset["stage"] not in CATALOG[key][2] for key in dataset["tutorial_ids"])
                or dataset["material"] not in {"PE", "PS", "PMMA"}
                or dataset["execution_validation"] not in {"PASS", "PARTIAL"}
                or dataset["scientific_validation"] not in STATES["scientific_status"]
                or not all(dataset[key] for key in ("conditions", "provenance", "license", "analysis_window"))):
            raise ValueError("Missing or invalid reference metadata, files or duplicate dataset ID.")
        datasets[dataset["dataset_id"]] = dataset
        for entry in dataset["files"]:
            file = below(base, entry["path"])
            if file in registered or file.suffix.lower() not in permitted.get(entry["role"], set()):
                raise ValueError("Unapproved reference path or file role.")
            registered.add(verified_file(base, entry))
    actual = {path.resolve() for path in base.rglob("*") if path.is_file()}
    if actual != registered:
        raise ValueError("Unregistered or missing reference artifact.")
    return datasets


def check_reference_page(root, datasets):
    content = (root / SOURCE / "reference_results.md").read_text(encoding="utf-8")
    if ("**Not yet available.**" in content) != (not datasets):
        raise ValueError("Reference results page availability is out of sync.")
    downloads = {(root / SOURCE / name).resolve() for name in DOWNLOAD.findall(content)}
    base = root / "docs/examples/reference_data"
    for key, dataset in datasets.items():
        required = (key, dataset["material"], dataset["stage"], dataset["scientific_validation"])
        if not any(all(value in line for value in required) for line in content.splitlines()):
            raise ValueError(f"Missing dataset scope or validation status on the reference page: {key}")
        if not all(below(base, item["path"]) in downloads for item in dataset["files"]):
            raise ValueError(f"Missing reference downloads for {key}.")


def check_guide_tables(root):
    back = csv_rows(root / BACKEND_MATRIX, GUIDE_FIELDS[BACKEND_MATRIX], ["feature", "backend"])
    protocol = csv_rows(root / PROTOCOLS, GUIDE_FIELDS[PROTOCOLS], ["stage", "parameter"])
    environment = csv_rows(root / ENVIRONMENT_MATRIX, GUIDE_FIELDS[ENVIRONMENT_MATRIX], ["environment_id"])
    valid_status = {"PASS", "FAIL", "NOT_RUN", "BLOCKED", "NOT_APPLICABLE"}
    if any(row["install_check"] not in valid_status or row["smoke_check"] not in valid_status for row in environment):
        raise ValueError("Unexpected documentation environment validation status.")
    table = (root / "docs/source/user_guide/backend_support.md").read_text(encoding="utf-8")
    for row in back:
        if (row["backend"] not in {"LAMMPS", "GROMACS"} or
                row["implementation_status"] not in {"supported", "conditional", "unsupported", "experimental", "unknown"}
                or row["validation_status"] not in {"tested_pass", "tested_fail", "not_run", "blocked",
                                                    "mixed", "historical_only", "not_applicable"}
                or f"{row['implementation_status']}; {row['conditions']}" not in table):
            raise ValueError("Backend guide and evidence matrix differ.")
    if "edges greater than twice the cutoff" not in table or "�" in table:
        raise ValueError("GROMACS cutoff notation was changed or corrupted.")
    values = {(row["stage"], row["parameter"]): row["automd_value"] for row in protocol}
    if (values["EQ", "stage steps and sampling"] != "7 triples; 1 fs; 5 million production steps"
            or values["TC", "production, decomposition and analysis"] != "5000000; 0.2; 500000; decomp=True; init=4000"
            or values["Tg", "nominal count per interval"] != "8000"):
        raise ValueError("AutoMD protocol anchors differ from the tutorial baseline.")
    tutorial_source = parse_python((root / EXAMPLES / "tutorial_common.py").read_text(encoding="utf-8"), "settings")
    constants = {node.targets[0].id: ast.literal_eval(node.value) for node in tutorial_source.body
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id in {"TC_PROTOCOL", "TG_WINDOWS", "EQ_STAGES", "SP_SAMPLE_CAP"}}
    if (constants["SP_SAMPLE_CAP"] != 31 or len(constants["EQ_STAGES"]) != 7
            or constants["TG_WINDOWS"]["cooling_rate"] != 8000
            or constants["TC_PROTOCOL"]["step"] != 5000000
            or constants["TC_PROTOCOL"]["step_decomp"] != 500000):
        raise ValueError("Tutorial settings no longer match the documented protocol anchors.")


def check_html(root, html, pages):
    parsed = load_pages(html)
    want = {"tutorials/" + page + ".html" for page in pages}
    if not want <= reachable_pages(parsed, html):
        raise ValueError("Unreachable tutorial HTML page.")
    for file in (root / EXAMPLES).iterdir():
        if file.suffix not in {".py", ".ipynb", ".json"}:
            continue
        copies = list(html.glob(f"_downloads/*/{file.name}"))
        if len(copies) != 1 or copies[0].read_bytes() != file.read_bytes():
            raise ValueError(f"Missing or mismatched HTML download: {file.name}")


def check(root, html=None):
    if not (root / ARTIFACT_CONTRACT).is_file():
        raise ValueError(f"Missing artifact contract: {ARTIFACT_CONTRACT}")
    rows = verify_matrix(root)
    pages = check_files(root, rows)
    datasets = check_reference(root)
    check_dataset_rows(root, rows, datasets)
    check_reference_page(root, datasets)
    check_guide_tables(root)
    if html:
        check_html(root, html, pages)
    print(f"Tutorial QA passed: {len(CATALOG)} lessons, {len(rows)} stage-mode records, {len(pages)} pages.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    try:
        check(args.root.resolve(), args.html.resolve() if args.html else None)
    except (ValueError, OSError, KeyError, SyntaxError, TypeError, IndexError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
