"""Audit RadonPy API docstrings without importing RadonPy."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
import re
import tokenize


FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
DEFINITIONS = (ast.ClassDef, *FUNCTIONS)
SCOPES = (ast.stmt, ast.ExceptHandler) + ((ast.match_case,) if hasattr(ast, "match_case") else ())
SECTIONS = {"Parameters", "Other Parameters", "Returns", "Yields", "Raises",
            "Warns", "Warnings", "Attributes", "Methods", "Notes",
            "References", "See Also", "Examples"}
LEGACY = re.compile(r"^\s*(?:args|arguments|parameters|optional args|returns?|raises|notes|examples)\s*:", re.I | re.M)
PARAMETER = re.compile(r"^(\*{0,2}\w+(?:\s*,\s*\*{0,2}\w+)*)\s*:\s*(\S.*)$")
DEFAULT_MARKER = re.compile(r"(?<![\w.`])default\b(?:\s+is\b|\s*[:=])?\s*", re.I)
DEFAULT_END = re.compile(r"^(?:$|[.;,:)](?=\s|[.;,:)]|$))")
LABELS = ("module", "class", "function", "method", "public", "constructor")
GROUPS = ("root", "core", "ff", "sim", "sim/preset", "dev", "excluding dev", "all")


def read_tree(path):
    with tokenize.open(path) as source:
        return ast.parse(source.read(), filename=str(path), type_comments=True)


def scoped_nodes(node):
    """Traverse compound statements without entering functions or classes."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, SCOPES):
            yield child
            if not isinstance(child, DEFINITIONS):
                yield from scoped_nodes(child)


def definitions(node, parents=()):
    """Yield module members and members of nested classes in source order."""
    for child in scoped_nodes(node):
        if isinstance(child, ast.ClassDef):
            yield child, (*parents, child.name), "class", node
            yield from definitions(child, (*parents, child.name))
        elif isinstance(child, FUNCTIONS):
            yield child, (*parents, child.name), "method" if parents else "function", node


def arguments(node, method=False):
    if not isinstance(node, FUNCTIONS):
        return []
    args = node.args
    positional = [*args.posonlyargs, *args.args]
    defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults
    kinds = ["posonly"] * len(args.posonlyargs) + ["positional-or-keyword"] * len(args.args)
    items = list(zip(positional, kinds, defaults))
    if args.vararg:
        items.append((args.vararg, "vararg", None))
    items.extend((arg, "kwonly", default) for arg, default in zip(args.kwonlyargs, args.kw_defaults))
    if args.kwarg:
        items.append((args.kwarg, "kwarg", None))
    static = any(isinstance(d, ast.Name) and d.id == "staticmethod" for d in node.decorator_list)
    return [
        {"name": arg.arg, "kind": kind, "default": ast.unparse(default) if default is not None else None,
         "annotation": ast.unparse(arg.annotation) if arg.annotation is not None else None}
        for index, (arg, kind, default) in enumerate(items)
        if not (index == 0 and method and not static and arg.arg in {"self", "cls"})
    ]


class ResultVisitor(ast.NodeVisitor):
    def __init__(self):
        self.returns = []
        self.yields = []

    def visit_Return(self, node):
        self.returns.append(node)

    def visit_Yield(self, node):
        self.yields.append(node)

    visit_YieldFrom = visit_Yield

    def visit_FunctionDef(self, node):
        pass

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef
    visit_Lambda = visit_FunctionDef


def result_section(node):
    visitor = ResultVisitor()
    if not isinstance(node, FUNCTIONS):
        return "", visitor, "class or module"
    for statement in node.body:
        visitor.visit(statement)
    if visitor.yields:
        return "Yields", visitor, ""
    if any(result.value is not None and not (isinstance(result.value, ast.Constant) and result.value.value is None)
           for result in visitor.returns):
        return "Returns", visitor, ""
    return "", visitor, "no explicit value-returning path"


def parse_sections(docstring):
    head = []
    sections = defaultdict(list)
    current = head
    lines = docstring.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        underline = lines[index + 1] if index + 1 < len(lines) else ""
        if line in SECTIONS and underline and set(underline) == {"-"}:
            current = []
            sections[line].append(current)
            index += 2
            continue
        current.append(line)
        index += 1
    return head, dict(sections)


def section_entries(lines, matcher):
    for index, line in enumerate(lines):
        match = matcher.fullmatch(line)
        if match is None:
            continue
        description = []
        for following in lines[index + 1:]:
            if following and not following[0].isspace():
                break
            if following.strip():
                description.append(following.strip())
        yield match, description


def entries(lines, matcher):
    return [(match.group(1), bool(description)) for match, description in section_entries(lines, matcher)]


def documented_defaults(text):
    """Extract explicit default expressions from one field declaration."""
    end = 0
    while (marker := DEFAULT_MARKER.search(text, end)) is not None:
        remaining = text[marker.end():]
        quoted = re.match(r"^``([^`]+)``", remaining)
        end = marker.end() + (quoted.end() if quoted else 0)
        yield quoted[1] if quoted else plain_default(remaining)


def plain_default(text):
    """Read one bare scalar or bracketed literal with an unambiguous end."""
    balance = 0
    try:
        for part in tokenize.generate_tokens(io.StringIO(text).readline):
            if part.string in {"(", "[", "{"}:
                balance += 1
            elif part.string in {")", "]", "}"}:
                balance -= 1
            elif balance or part.string in {"+", "-"}:
                continue
            elif part.type not in {tokenize.NAME, tokenize.NUMBER, tokenize.STRING}:
                break
            if balance == 0:
                boundary = part.end[1]
                suffix = text[boundary:]
                ends_sentence = (part.type == tokenize.NUMBER and part.string.endswith(".")
                                 and re.match(r"^\s+[A-Za-z]", suffix))
                if DEFAULT_END.match(suffix.lstrip()) or ends_sentence:
                    return text[:boundary]
                break
    except (IndentationError, tokenize.TokenError):
        pass
    return None


def literal_identity(value):
    """Normalize safe literal values, preserving bool and container types."""
    kind = type(value)
    if kind in {int, float}:
        return "number", value
    if kind in {str, bool, type(None)}:
        return kind, value
    if kind in {list, tuple}:
        return kind, tuple(map(literal_identity, value))
    if kind is dict:
        return kind, frozenset((literal_identity(key), literal_identity(item)) for key, item in value.items())
    raise ValueError("unsupported default literal type")


def default_findings(params, declarations):
    findings = {f"default_{key}": [] for key in ("checked", "mismatch", "unchecked", "undocumented")}
    for param in params:
        name, signature = param["name"], param["default"]
        if param["kind"] in {"vararg", "kwarg"}:
            continue
        values = list(dict.fromkeys(declarations.get(name, [])))
        if not values:
            if signature is not None:
                findings["default_undocumented"].append(name)
            continue
        try:
            actual = literal_identity(ast.literal_eval(signature)) if signature is not None else None
        except (ValueError, SyntaxError):
            findings["default_unchecked"].append({"parameter": name, "reason": "non-literal signature"})
            continue
        mismatches = []
        ambiguous = False
        for value in values:
            try:
                if literal_identity(ast.literal_eval(value)) != actual:
                    mismatches.append(value)
            except (ValueError, SyntaxError):
                ambiguous = True
        if mismatches:
            findings["default_mismatch"].append({"parameter": name, "signature": signature, "documented": mismatches})
        elif ambiguous:
            findings["default_unchecked"].append({"parameter": name, "reason": "non-literal or ambiguous documentation"})
        else:
            findings["default_checked"].append(name)
    return findings


def audit(root, reviews=None, paths=None):
    reviews = reviews or {}
    for source in sorted(root.glob("radonpy/**/*.py") if paths is None else paths):
        path = source.relative_to(root).as_posix()
        tree = read_tree(source)
        constructors = {}
        for candidate, _, kind, parent in definitions(tree):
            if kind == "method" and candidate.name == "__init__":
                constructors.setdefault(parent, candidate)
        counter = Counter()
        for node, names, kind, owner in [(tree, (), "module", None), *definitions(tree)]:
            name = ".".join(names) or "<module>"
            counter[name, kind] += 1
            constructor = kind == "method" and node.name == "__init__"
            visibility = ("module" if kind == "module" else "constructor" if constructor else
                          "internal" if any(part.startswith("_") for part in names) else "public")
            doc = ast.get_docstring(node) or ""
            has_doc = bool(doc.strip())
            head, sections = parse_sections(doc)
            style = "missing" if not has_doc else "legacy" if LEGACY.search("\n".join(head)) else "numpy" if sections else "summary"
            signature_node = constructors.get(node) if kind == "class" else node
            params = arguments(signature_node, kind in {"method", "class"})
            if style == "summary" and params and not constructor:
                style = "unstructured"
            resolution = ""
            parameter_section = sections.get("Parameters", [])
            if constructor and not parameter_section and "class docstring" in doc.lower():
                _, owner_sections = parse_sections(ast.get_docstring(owner) or "")
                parameter_section = owner_sections.get("Parameters", [])
                if parameter_section:
                    resolution = ".".join(names[:-1])
            elif kind == "class" and signature_node is not None:
                resolution = name + ".__init__"
            elif kind == "class" and node.bases and not params:
                resolution = "inherited API: " + ", ".join(ast.unparse(base) for base in node.bases)
            documented = Counter()
            empty_descriptions = set()
            bad_varargs = set()
            declarations = defaultdict(list)
            expected = {p["name"]: p["kind"] for p in params}
            for block in parameter_section:
                for match, description in section_entries(block, PARAMETER):
                    defaults = [*documented_defaults(match.group(2)), *documented_defaults(" ".join(description))]
                    for raw in match.group(1).split(","):
                        field = raw.strip()
                        plain = field.lstrip("*")
                        documented[plain] += 1
                        declarations[plain].extend(defaults)
                        if not description:
                            empty_descriptions.add(plain)
                        stars = {"vararg": "*", "kwarg": "**"}.get(expected.get(plain), "")
                        if field != stars + plain:
                            bad_varargs.add(plain)

            missing = sorted(set(expected) - set(documented) | empty_descriptions)
            extra = sorted(set(documented) - set(expected))
            duplicates = sorted(p for p, count in documented.items() if count > 1)
            required, _, exception = result_section(node)
            result_blocks = sections.get(required, [])
            result_types = re.compile(r"^(\S.*)$")
            present = any(described for block in result_blocks for _, described in entries(block, result_types))
            summary = next((line.strip() for line in head if line.strip()), "")
            unknown = (not summary or summary.lower().rstrip(".") in {"todo", "a function", "tbd"} or
                       any(len(group) > 1 for group in sections.values()) or
                       bool(set(sections) & ({"Returns", "Yields"} - {required})) or bool(bad_varargs))
            status = reviews.get((path, name), {})
            problems = [label for condition, label in (
                (not has_doc, "missing_docstring"), (style == "legacy", "legacy_style"),
                (missing, "missing_parameters"), (extra, "extra_parameters"),
                (duplicates, "duplicate_parameters"), (required and not present, "missing_returns"),
                (has_doc and unknown, "unknown_or_review"),
            ) if condition]
            if not required and not exception:
                exception = "no result section required"
            yield {
                "path": path, "qualified_name": name, "kind": kind, "occurrence": counter[name, kind],
                "line": getattr(node, "lineno", 1), "visibility": visibility,
                "is_development": path.startswith("radonpy/dev/"), "has_docstring": has_doc,
                "style": style, "parameter_count": len(params), "signature": params,
                "parameter_source": resolution, "missing_parameters": missing,
                "extra_parameters": extra, "duplicate_parameters": duplicates,
                "incorrect_variadic_prefix": sorted(bad_varargs), "returns_required": required,
                "returns_present": present, "result_exception": exception,
                "structural_status": "complete" if not problems else "review",
                "structural_issues": problems,
                "review_status": status.get("category", "pending"),
                "evidence": status.get("evidence", f"{path}:{name}"),
                **default_findings(params, declarations),
            }


def group_for(path):
    parts = path.split("/")
    if len(parts) == 2:
        return "root"
    return "sim/preset" if parts[1:3] == ["sim", "preset"] else parts[1]


def selected(row, group, label):
    return (group in (group_for(row["path"]), "all") or (group == "excluding dev" and not row["is_development"])) and label in (row["kind"], row["visibility"])


def summary(rows):
    lines = ["| Area | Metric | " + " | ".join(LABELS) + " |", "|---|---|" + "---:|" * len(LABELS)]
    for group in GROUPS:
        for label, criterion in (("Coverage", lambda r: r["has_docstring"]),
                                 ("Structural", lambda r: r["structural_status"] == "complete")):
            counts = []
            for kind in LABELS:
                group_rows = [row for row in rows if selected(row, group, kind)]
                counts.append(f"{sum(bool(criterion(row)) for row in group_rows)}/{len(group_rows)}")
            lines.append(f"| {group} | {label} | " + " | ".join(counts) + " |")
    lines.extend(["", "Coverage counts nonblank AST docstrings. Structural counts check signatures, described fields,",
                  "duplicate fields, NumPy sections and explicit result paths. Definitions inside functions are",
                  "excluded. Public candidates use name visibility. Constructors form a separate subset of methods.",
                  "Class parameter lists use their direct constructors. Constructor cross-references are resolved",
                  "to the corresponding class. Classes with inherited constructors have no direct signature.",
                  "Modules, classes, and routines without a value-returning path need no result section.",
                  "Generators require Yields. The structural checks do not determine scientific correctness.", "",
                  "| Finding | Count |", "|---|---:|"])
    counts = Counter(issue for row in rows for issue in row["structural_issues"])
    for issue in ("missing_docstring", "missing_parameters", "extra_parameters", "duplicate_parameters",
                  "missing_returns", "unknown_or_review", "legacy_style"):
        lines.append(f"| {issue} | {counts[issue]} |")
    lines.extend(["", "### Documented defaults", "",
                  "Counts are per parameter and include both class and constructor inventory rows.",
                  "Matches compare safe Python literals in NumPy Parameters to the signature. Variadic",
                  "arguments are excluded. Dynamic or ambiguous defaults are reported as unchecked.",
                  "Undocumented defaults are counted separately. This check does not validate types, units,",
                  "whether arguments are used, or scientific explanations.", "", "| Finding | Count |", "|---|---:|"])
    for label in ("checked", "mismatch", "unchecked", "undocumented"):
        lines.append(f"| default_{label} | {sum(len(row[f'default_{label}']) for row in rows)} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    review = {}
    if args.review:
        with args.review.open(encoding="utf-8", newline="") as stream:
            for record in csv.DictReader(stream):
                review.setdefault((record["path"], record["qualified_name"]), record)
    records = list(audit(args.root, review))
    if not records:
        parser.error("no radonpy Python sources found")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "coverage.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, records[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
                             for key, value in row.items()})
    (args.out_dir / "coverage.json").write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out_dir / "coverage_summary.md").write_text(summary(records), encoding="utf-8")


if __name__ == "__main__":
    main()
