"""Verify that a source tree differs only in docstrings and allowed reports."""
import argparse
import ast
import codecs
import hashlib
import io
from pathlib import Path
import re
import tokenize


DOC_NODES = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
EXCLUDED = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


def first_string(node):
    if isinstance(node, DOC_NODES) and node.body:
        first = node.body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            return first
    return None


class StripDocstrings(ast.NodeTransformer):
    def generic_visit(self, node):
        if first_string(node) is not None:
            node.body = node.body[1:]
        if isinstance(node, ast.TypeIgnore):
            node.lineno = 0
        return super().generic_visit(node)


def source_view(data, filename):
    encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
    bom = data.startswith(codecs.BOM_UTF8)
    if bom:
        data = data[len(codecs.BOM_UTF8):]
    text = data.decode(encoding)
    tree = ast.parse(text, filename=filename, type_comments=True)
    # AST columns count UTF-8 bytes, regardless of the source encoding.
    lines = re.findall(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+$", text)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))

    def position(line_number, byte_column):
        index = line_number - 1
        return offsets[index] + len(lines[index].encode("utf-8")[:byte_column].decode("utf-8"))

    ranges = []
    for node in ast.walk(tree):
        statement = first_string(node)
        if statement is None:
            continue
        start = position(statement.lineno, statement.col_offset)
        end = position(statement.end_lineno, statement.end_col_offset)
        left = offsets[statement.lineno - 1]
        right = offsets[statement.end_lineno]
        before = text[left:start]
        after = text[end:right]
        if not before.strip() and not after.strip():
            # Indentation and one line terminator are part of a standalone docstring line.
            start, end = left, right
        elif after.lstrip(" \t").startswith(";"):
            # On a shared line the separator belongs to the removed statement.
            end += re.match(r"[ \t]*;[ \t]*", after).end()
        ranges.append((start, end))
    for start, end in sorted(ranges, reverse=True):
        text = text[:start] + text[end:]
    newline_kinds = frozenset(re.findall(rb"\r\n|\r|\n", data))
    normalized = ast.dump(StripDocstrings().visit(tree), include_attributes=False)
    return encoding, bom, newline_kinds, text, normalized


def hash_file(path):
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest(root):
    return {
        path.relative_to(root).as_posix(): hash_file(path)
        for path in sorted(root.rglob("*"))
        if not (EXCLUDED & set(path.relative_to(root).parts))
        and path.suffix not in {".pyc", ".pyo"}
        and path.is_file()
    }


def allowed_new(path):
    return path.startswith(("docs/docstrings/", "tools/docstrings/"))


def compare(before, after, allow_modified=()):
    original = manifest(before)
    edited = manifest(after)
    allowed = set(allow_modified)
    errors = [f"{path}: allowed modification is not an existing baseline file" for path in sorted(allowed - original.keys())]
    for path in sorted(original.keys() | edited.keys()):
        if path not in original:
            if not allowed_new(path):
                errors.append(f"{path}: unexpected added file")
            continue
        if path not in edited:
            errors.append(f"{path}: missing file")
            continue
        if original[path] == edited[path]:
            continue
        if not (path.startswith("radonpy/") and path.endswith(".py")):
            if path not in allowed:
                errors.append(f"{path}: non-target SHA-256 changed")
            continue
        try:
            old = source_view((before / path).read_bytes(), str((before / path).resolve()))
            new = source_view((after / path).read_bytes(), str((after / path).resolve()))
        except (SyntaxError, UnicodeError) as error:
            errors.append(f"{path}: {error}")
            continue
        if old[:2] != new[:2] or (old[2] and old[2] != new[2]):
            errors.append(f"{path}: encoding, BOM, or newline conventions changed")
        if old[3] != new[3]:
            errors.append(f"{path}: source outside docstring ranges changed")
        if old[4] != new[4]:
            errors.append(f"{path}: normalized AST changed")
    for path in sorted(original.keys() & edited.keys()):
        if path.startswith("radonpy/") and path.endswith(".py") and original[path] == edited[path]:
            try:
                source_view((after / path).read_bytes(), str((after / path).resolve()))
            except (SyntaxError, UnicodeError) as error:
                errors.append(f"{path}: {error}")
    if not any(path.startswith("radonpy/") and path.endswith(".py") for path in original):
        errors.append("baseline contains no radonpy Python sources")
    return errors, original, edited


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--allow-modified", action="append", default=[], metavar="PATH",
                        help="Allow changing one existing non-package file by exact root-relative path. Repeat for multiple files.")
    args = parser.parse_args()
    errors, original, edited = compare(args.before, args.after, args.allow_modified)
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for name, records in (("before", original), ("after", edited)):
            lines = "".join(f"{digest}  {path}\n" for path, digest in records.items())
            (args.out_dir / f"{name}.sha256").write_text(lines, encoding="utf-8")
    print("\n".join(["FAIL" if errors else "PASS", *errors]))
    print(f"{len(original)} baseline files and {len(edited)} edited files inventoried")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
