"""Run numpydoc's AST validator and classify every finding."""

import argparse
import ast
from collections import Counter
import csv
import json
from pathlib import Path
import re
import tokenize

from numpydoc.hooks.validate_docstrings import DocstringVisitor, parse_config

REQUIRED = {
    "GL06", "GL08", "GL09", "PR01", "PR02", "PR03", "PR04", "PR05", "PR07",
    "RT01", "RT02", "RT03", "RT05", "YD01", "YD02", "YD03",
}
FIELDS = ("path", "qualified_name", "line", "check_code", "message",
          "classification", "disposition", "reason")


def classify(code, row, message):
    if row is None:
        return "scope", "out_of_scope", "Local definition absent from the Phase 1 API inventory."
    if (code == "PR01" and row["visibility"] == "constructor" and row["parameter_source"]
            and row["structural_status"] == "complete"):
        reported = set(re.findall(r"'(\*{0,2}\w+)'", message))
        signature = {arg["name"] for arg in row["signature"]}
        if reported and {name.lstrip("*") for name in reported} <= signature:
            return "false_positive", "accepted", f"Parameters are documented on {row['parameter_source']}."
    if code in {"RT01", "YD01"} and not row["returns_required"]:
        return "false_positive", "accepted", "Phase 1 AST confirms no documented value path is required."
    if code in REQUIRED:
        return "required", "fix", "Checks required parameter, result or docstring structure."
    return "style", "deferred", "Editorial style or optional sections are outside this phase."


def check(root, coverage):
    with coverage.open(encoding="utf-8", newline="") as source:
        audited = {}
        for row in csv.DictReader(source):
            name = row["qualified_name"]
            stem = Path(row["path"]).stem
            name = stem if name == "<module>" else f"{stem}.{name}"
            row["signature"] = json.loads(row["signature"])
            audited[row["path"], name, int(row["line"])] = row
    config = parse_config(root)
    for file in sorted(root.glob("radonpy/**/*.py")):
        path = file.relative_to(root).as_posix()
        visitor = DocstringVisitor(filepath=str(file), config=config)
        # The stock CLI opens files using the Windows locale. Use declared
        # Python source encodings with the same AST visitor and check set.
        with tokenize.open(file) as source:
            visitor.visit(ast.parse(source.read(), filename=str(file)))
        for location, qualified, code, message in visitor.findings:
            line = int(location.rsplit(":", 1)[1])
            classification, disposition, reason = classify(code, audited.get((path, qualified, line)), message)
            yield dict(zip(FIELDS, (path, qualified.partition(".")[2] or "<module>",
                                    line, code, message, classification, disposition, reason)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(check(args.root, args.coverage))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    counts = Counter(row["classification"] for row in rows)
    print(f"numpydoc findings: {len(rows)} total; {counts['required']} required; "
          f"{counts['style']} deferred style; {counts['false_positive']} false positives; "
          f"{counts['scope']} local definitions")
    for row in rows:
        if row["classification"] == "required":
            print(f"{row['path']}:{row['line']}: {row['check_code']} {row['message']}")
    return int(bool(counts["required"]))


if __name__ == "__main__":
    raise SystemExit(main())
