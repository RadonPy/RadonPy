"""Build the documentation and run all mandatory local documentation checks."""

import argparse
import csv
import importlib.metadata
from importlib.abc import MetaPathFinder
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
BUILD = ROOT / "docs" / "_build"
SOURCE = ROOT / "docs" / "source"
EXPECTED = {"module": 38, "class": 88, "function": 246, "method": 450, "public": 668, "constructor": 69}


class RadonPyImportGuard(MetaPathFinder):
    """Reject runtime imports while allowing AutoAPI to read source files."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] == "radonpy":
            raise ImportError(f"Documentation build attempted a real import of {fullname}")
        return None


def refuse_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError(f"Documentation build attempted network access ({event})")


def guarded_sphinx(arguments):
    if any(name.partition(".")[0] == "radonpy" for name in sys.modules):
        raise RuntimeError("RadonPy was imported before the documentation build")
    sys.meta_path.insert(0, RadonPyImportGuard())
    sys.addaudithook(refuse_network)
    from sphinx.cmd.build import main
    return main(arguments)


def check_audit(coverage):
    with coverage.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    counts = {
        kind: sum(kind in (row["kind"], row["visibility"]) for row in rows)
        for kind in EXPECTED
    }
    errors = []
    if counts != EXPECTED:
        errors.append(f"Unexpected API counts: {counts}. Review and update the documented inventory baseline.")
    for row in rows:
        if (row["has_docstring"] != "True" or row["structural_status"] != "complete"
                or json.loads(row["default_mismatch"])):
            errors.append(f"{row['path']}:{row['qualified_name']}: failed coverage, structure or default check")
    return errors


def clean_generated():
    for path in (SOURCE / "autoapi", BUILD / "html"):
        if path.exists():
            if not path.is_dir() or path.is_symlink() or path.resolve() != path:
                raise ValueError(f"Expected an ordinary generated directory at {path}")
            shutil.rmtree(path)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--guarded-sphinx":
        return guarded_sphinx(sys.argv[2:])

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="Audit, build logs and QA CSV output directory")
    parser.add_argument("--clean", action="store_true", help="Remove generated AutoAPI source and HTML before building")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    if any(out.is_relative_to(path) for path in (SOURCE / "autoapi", BUILD / "html")):
        parser.error("Choose a reports directory outside the generated source and HTML directories.")
    try:
        importlib.metadata.distribution("radonpy-pypi")
    except importlib.metadata.PackageNotFoundError:
        pass
    else:
        parser.error("Use the documentation environment without the RadonPy distribution installed.")
    if args.clean:
        clean_generated()
    out.mkdir(parents=True, exist_ok=True)

    commands = [
        ["-m", "pip", "check"],
        [ROOT / "tools/docstrings/audit_docstrings.py", "--root", ROOT, "--review",
         ROOT / "docs/docstrings/review.csv", "--out-dir", out],
    ]
    for command in commands:
        subprocess.run([sys.executable, *map(str, command)], cwd=ROOT, check=True)

    coverage = out / "coverage.csv"
    errors = check_audit(coverage)
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")

    subprocess.run([sys.executable, str(TOOLS / "check_numpydoc.py"),
                    "--root", str(ROOT), "--coverage", str(coverage),
                    "--out", str(out / "numpydoc_findings.csv")], cwd=ROOT, check=True)
    print("Running strict Sphinx HTML build with runtime RadonPy imports and network access blocked.", flush=True)
    build_log = out / "sphinx-build.log"
    with build_log.open("wb") as log:
        result = subprocess.run([
            sys.executable, __file__, "--guarded-sphinx", "-b", "html", "-E", "-a",
            "-n", "-W", "--keep-going", "-T", "-w", str(out / "sphinx-warnings.log"),
            str(SOURCE), str(BUILD / "html"),
        ], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        parser.exit(result.returncode, build_log.read_text(encoding="utf-8", errors="replace"))
    subprocess.run([sys.executable, str(TOOLS / "check_api_inventory.py"),
                    "--coverage", str(coverage), "--html", str(BUILD / "html"),
                    "--out", str(out / "api_inventory.csv")], cwd=ROOT, check=True)
    print(f"Documentation checks passed. Open {BUILD / 'html' / 'index.html'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
