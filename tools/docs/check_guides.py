"""Validate guide navigation, example metadata, and shared script/notebook inputs."""

import argparse
import ast
import csv
import json
from pathlib import Path
import re
import sys

from check_api_inventory import load_pages, reachable_pages
from qa_paths import EXAMPLE_MATRIX


TOCTREES = {
    "index": {"overview", "installation", "getting_started/index", "user_guide/index",
              "tutorials/index", "api_guide", "known_limitations", "resources"},
    "getting_started/index": {"first_structure", "first_md_lammps"},
    "user_guide/index": {"concepts", "molecular_preparation", "polymer_construction",
                        "force_fields", "simulation_cells", "molecular_dynamics", "lammps",
                        "gromacs", "backend_support", "equilibration", "properties/index",
                        "polymer_informatics", "automd", "reproducibility", "advanced", "troubleshooting"},
    "user_guide/properties/index": {"equilibrium", "optical", "thermal_conductivity",
                                  "glass_transition", "solubility_parameters", "dielectric",
                                  "oriented_structures"},
}
EXAMPLES = {
    "GS-01": ("getting_started/first_structure", "first_structure", "run_structure"),
    "GS-02": ("getting_started/first_md_lammps", "first_md_lammps", "run_lammps"),
    "GMX-01": ("user_guide/gromacs", "", ""),
    "QM-01": ("installation", "", ""),
    "ENV-MIN": ("installation", "", ""),
    "ENV-SCI": ("installation", "", ""),
    "LMP-BUILD": ("user_guide/lammps", "", ""),
}

EXAMPLES_DIR = Path("docs/examples/getting_started")
MATRIX_FIELDS = ("example_id", "guide", "script", "notebook", "mode", "dependencies",
                 "engine", "required_inputs", "validation_level", "status", "evidence", "notes")
STATUS = {"PASS", "FAIL", "BLOCKED", "NOT_RUN", "NOT_APPLICABLE"}
FENCE = re.compile(r"^```(.*?)\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)
DOWNLOAD = re.compile(r"\{download\}`[^`<>]+<([^>]+)>`")


def read_source(path):
    return path.read_text(encoding="utf-8")


def parse_python(code, origin):
    return ast.parse(code, filename=str(origin), feature_version=(3, 9))


def fenced(text):
    for match in FENCE.finditer(text):
        yield match.group(1).strip(), match.group(2)


def validate_notebook(path, script, entry_point):
    notebook = json.loads(read_source(path))
    if notebook["nbformat"] != 4 or not notebook["cells"]:
        raise ValueError(f"{path}: expected notebook format 4 and at least one cell")
    cells = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            if cell["execution_count"] is not None or cell["outputs"] != []:
                raise ValueError(f"{path}: code outputs and counts must be cleared")
            source = "".join(cell["source"])
            parse_python(source, path)
            cells.append(source)
    code = parse_python("\n".join(cells), path)
    imports = [node for node in code.body if isinstance(node, ast.ImportFrom)]
    entry = next((node for node in script.body
                  if isinstance(node, ast.FunctionDef) and node.name == entry_point), None)
    if entry is None or len(imports) != 1 or imports[0].module != path.stem or [
        (alias.name, alias.asname) for alias in imports[0].names
    ] != [(entry_point, None)]:
        raise ValueError(f"{path}: notebook must import the matching script function")
    calls = [node for node in ast.walk(code) if isinstance(node, ast.Call)]
    if (len(calls) != 1 or not isinstance(calls[0].func, ast.Name)
            or calls[0].func.id != entry_point or calls[0].args
            or [kw.arg for kw in calls[0].keywords] != ["output_dir"]
            or ast.literal_eval(calls[0].keywords[0].value) != "runs"):
        raise ValueError(f"{path}: notebook must run the same defaults as the script")


def guide_paths(root):
    source = root / "docs/source"
    docs = set(TOCTREES)
    for page, expected in TOCTREES.items():
        path = source / (page + ".md")
        body = read_source(path)
        entries = [
            line.strip() for label, block in fenced(body) if label == "{toctree}"
            for line in block.splitlines() if line.strip() and not line.startswith(":")
        ]
        if len(entries) != len(set(entries)) or not expected.issubset(entries):
            raise ValueError(f"{path}: duplicate or missing toctree entries")
        if any("autoapi" in entry for entry in entries):
            raise ValueError(f"{path}: use AutoAPI's automatically added entry")
        parent = Path(page).parent
        docs.update((parent / name).as_posix() for name in expected)
    return docs


def validate_examples(root):
    matrix = root / EXAMPLE_MATRIX
    with matrix.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != MATRIX_FIELDS:
            raise ValueError(f"{matrix}: unexpected columns")
        records = list(reader)
    if len(records) != len(EXAMPLES) or {r["example_id"] for r in records} != EXAMPLES.keys():
        raise ValueError(f"{matrix}: missing or unregistered examples")
    for row in records:
        guide, stem, entry = EXAMPLES[row["example_id"]]
        page = root / "docs/source" / (guide + ".md")
        if row["guide"] != page.relative_to(root).as_posix() or row["status"] not in STATUS or not row["evidence"]:
            raise ValueError(f"{matrix}: invalid record for {row['example_id']}")
        text = read_source(page)
        if not stem:
            if row["script"] or row["notebook"]:
                raise ValueError(f"{matrix}: unexpected files for {row['example_id']}")
            if row["example_id"] == "GMX-01":
                blocks = [body for label, body in fenced(text) if label == "python"]
                if len(blocks) != 1:
                    raise ValueError(f"{page}: expected one registered GROMACS snippet")
                parse_python(blocks[0], page)
            continue
        script, notebook = [EXAMPLES_DIR / (stem + suffix) for suffix in (".py", ".ipynb")]
        if [row["script"], row["notebook"]] != [script.as_posix(), notebook.as_posix()]:
            raise ValueError(f"{matrix}: unexpected file names for {row['example_id']}")
        downloads = {(page.parent / path).resolve() for path in DOWNLOAD.findall(text)}
        includes = {
            (page.parent / label.removeprefix("{literalinclude} ")).resolve()
            for label, _ in fenced(text) if label.startswith("{literalinclude} ")
        }
        required = {(root / script).resolve(), (root / notebook).resolve()}
        if not required.issubset(downloads) or (root / script).resolve() not in includes:
            raise ValueError(f"{page}: missing script include or example downloads")
        if stem == "first_md_lammps" and (root / EXAMPLES_DIR / "first_structure.py").resolve() not in downloads:
            raise ValueError(f"{page}: missing companion structure download")
        validate_notebook(root / notebook, parse_python(read_source(root / script), root / script), entry)


def check(root, html=None):
    docs = guide_paths(root)
    for name in sorted(docs):
        path = root / "docs/source" / (name + ".md")
        text = read_source(path)
        if not text.startswith("# ") or not text.partition("\n")[2].strip():
            raise ValueError(f"{path}: incomplete guide")
        for target in DOWNLOAD.findall(text):
            if not (path.parent / target).is_file():
                raise ValueError(f"{path}: download does not exist: {target}")
    validate_examples(root)
    if html:
        rendered = load_pages(html)
        visited = reachable_pages(rendered, html)
        missing = {name + ".html" for name in docs} - visited
        if missing:
            raise ValueError(f"Guide pages missing or absent from toctrees: {sorted(missing)}")
    print(f"Guide QA passed: {len(docs)} pages, {len(EXAMPLES)} example records.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--html", type=Path, help="Check reachability in a built site")
    args = parser.parse_args()
    try:
        check(args.root.resolve(), args.html.resolve() if args.html else None)
    except (OSError, ValueError, SyntaxError, KeyError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
