"""Optional historical Phase 2 comparison requiring an explicit source snapshot and manifest."""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docstrings"))
from verify_docstring_only import EXCLUDED, hash_file, source_view


RAW_PATH = "radonpy/sim/preset/elong.py"
NORMAL_LABEL = rb"ax.set_xlabel('Electric field / V$\mathrm{\AA}^{-1}$', fontsize=16)"
RAW_LABEL = NORMAL_LABEL.replace(b"('", b"(r'", 1)
EXISTING_EDITS = {
    ".gitignore", "README.md",
    "docs/docstrings/coverage_after.csv", "docs/docstrings/coverage_summary.md",
    "docs/docstrings/IMPLEMENTATION_REPORT.md", "docs/docstrings/review.csv",
    "docs/docstrings/review.md",
}
NEW_FILES = {
    ".github/workflows/docs.yml", "docs/README.md", "docs/requirements.in",
    "docs/requirements.txt", "docs/readthedocs.yaml.example",
    "docs/source/conf.py", "docs/source/index.md", "docs/source/overview.md",
    "docs/source/installation.md", "docs/source/api_guide.md",
    "docs/source/known_limitations.md", "docs/source/resources.md",
    "docs/phase2/IMPLEMENTATION_REPORT.md", "docs/phase2/api_inventory.csv",
    "docs/phase2/numpydoc_findings.csv", "docs/phase2/warning_review.md",
    "tools/docs/check_api_inventory.py", "tools/docs/check_docs.py",
    "tools/docs/check_numpydoc.py", "tools/docs/check_source_integrity.py",
    "tools/docs/test_docs.py",
}
GENERATED = {"docs/source/autoapi", "docs/_build"}


def package_difference(before, after, path):
    left = before.read_bytes()
    right = after.read_bytes()
    old = source_view(left, str(before))
    new = source_view(right, str(after))
    if old[4] != new[4]:
        return "normalized AST changed"
    if path == RAW_PATH and left.count(NORMAL_LABEL) == right.count(RAW_LABEL) == 1 and NORMAL_LABEL not in right:
        left = left.replace(NORMAL_LABEL, RAW_LABEL, 1)
        old = source_view(left, str(before))
    if old[:4] != new[:4]:
        return "source outside docstrings, encoding, or newlines changed"
    return ""


def workspace_manifest(root):
    result = {}
    for directory, children, files in os.walk(root):
        parent = Path(directory)
        children[:] = [
            name for name in children
            if name not in EXCLUDED
            and (parent / name).relative_to(root).as_posix() not in GENERATED | {"RadonPy-docstrings"}
        ]
        for name in files:
            path = parent / name
            if path.suffix not in {".pyc", ".pyo"}:
                result[path.relative_to(root).as_posix()] = hash_file(path)
    return result


def inspect_sources(before, after, original):
    current = workspace_manifest(after)
    packages = {
        path.relative_to(before).as_posix()
        for path in before.glob("radonpy/**/*.py")
    }
    problems = []
    for path in sorted(packages):
        if path not in current:
            continue  # reported by the workspace comparison
        error = package_difference(before / path, after / path, path)
        if error:
            problems.append(f"{path}: {error}")

    for path in sorted(original.keys() | current.keys()):
        if path not in current:
            problems.append(f"{path}: file removed")
        elif path not in original and path not in NEW_FILES:
            problems.append(f"{path}: unexpected added file")
        elif path in original and original[path] != current[path] and path not in packages | EXISTING_EDITS:
            problems.append(f"{path}: unexpected SHA-256 change")
    return problems, current, len(packages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True, help="Extracted package source snapshot")
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="SHA-256 and root-relative paths after migration")
    parser.add_argument("--out", type=Path, required=True, help="Final SHA-256 manifest path")
    args = parser.parse_args()
    original = {
        name: digest for digest, name in (line.split("  ", 1) for line in args.manifest.read_text(encoding="utf-8").splitlines())
    }
    errors, current, sources = inspect_sources(args.before, args.after, original)
    expected = {name for name in original if name.startswith("radonpy/") and name.endswith(".py")}
    if sources != 38 or expected != {path.relative_to(args.before).as_posix() for path in args.before.glob("radonpy/**/*.py")}:
        errors.append("Expected 38 package sources in the archive and workspace manifest.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(f"{digest}  {path}\n" for path, digest in sorted(current.items())), encoding="utf-8")
    for error in errors:
        print(error)
    print(f"{'FAIL' if errors else 'PASS'}: {sources} package sources, {len(original)} baseline files, {len(current)} final files")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
