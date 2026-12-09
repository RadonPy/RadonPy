"""Check Sphinx inventory registrations, rendered API objects, and local links."""

import argparse
from collections import Counter, deque
import csv
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

from sphinx.util.inventory import InventoryFile


DOMAIN_TYPES = {
    "module": {"py:module"},
    "class": {"py:class", "py:exception"},
    "function": {"py:function"},
    "method": {"py:method", "py:property"},
}
VOID_ELEMENTS = set("area base br col embed hr img input link meta param source track wbr".split())


def module_name(source_path):
    path = PurePosixPath(source_path)
    parts = path.parent.parts if path.name == "__init__.py" else path.with_suffix("").parts
    return ".".join(parts)


def expected_entries(coverage):
    names = set()
    with coverage.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            kind = row["kind"]
            if kind != "module" and row["visibility"] != "public":
                continue
            module = module_name(row["path"])
            name = module if kind == "module" else f"{module}.{row['qualified_name']}"
            if name in names:
                raise ValueError(f"Multiple audited definitions share the inventory name {name}")
            names.add(name)
            yield row, name, module


@dataclass
class Description:
    signature: bool = False
    body: bool = False


class Page(HTMLParser):
    """Read the HTML emitted by the Python domain and the theme."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.anchors = set()
        self.entries = {}
        self.module_bodies = set()
        self.links = set()
        self.toctree = set()
        self.experimental = False

    def handle_starttag(self, tag, values):
        attrs = dict(values)
        classes = set(attrs.get("class", "").split())
        anchor = attrs.get("id")
        if anchor:
            self.anchors.add(anchor)
        if tag == "a" and attrs.get("href"):
            href = attrs["href"]
            self.links.add(href)
            if any("toctree-wrapper" in parent[1] for parent in self.stack):
                self.toctree.add(href)
        if tag in VOID_ELEMENTS:
            return

        detail = None
        if tag == "dl" and "py" in classes:
            detail = Description()
        elif tag == "dt" and anchor:
            for parent, _, entry in reversed(self.stack):
                if parent == "dl" and isinstance(entry, Description):
                    self.entries[anchor] = entry
                    break
        elif tag == "section":
            detail = {anchor} if anchor and anchor.startswith("module-") else set()
        elif tag == "span" and anchor and anchor.startswith("module-"):
            for parent, _, section_modules in reversed(self.stack):
                if parent == "section":
                    section_modules.add(anchor)
                    break
        self.stack.append((tag, classes, detail))

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                del self.stack[index:]
                break

    def handle_data(self, data):
        if not data.strip():
            return
        if "This module is experimental and may change." in data:
            self.experimental = True
        tags = []
        for tag, _, detail in reversed(self.stack):
            if tag == "dl" and isinstance(detail, Description):
                if "dt" in tags and "dd" not in tags and any(
                    "sig-name" in classes for _, classes, _ in self.stack
                ):
                    detail.signature = True
                if "dd" in tags:
                    detail.body = True
                return
            if tag == "section" and "p" in tags and detail:
                self.module_bodies.update(detail)
            tags.append(tag)


def load_pages(html):
    pages = {}
    for path in sorted(html.rglob("*.html")):
        page = Page()
        page.feed(path.read_text(encoding="utf-8"))
        page.close()
        pages[path.relative_to(html).as_posix()] = page
    return pages


def local_target(current, href, html):
    url = urlsplit(href)
    if url.scheme or url.netloc:
        return None
    path = unquote(url.path)
    source = PurePosixPath(current)
    if not path:
        target = html / source
    elif path.startswith("/"):
        target = html / path.lstrip("/")
    else:
        target = html / source.parent / path
    if target.is_dir():
        target /= "index.html"
    try:
        relative = target.resolve().relative_to(html).as_posix()
    except ValueError:
        raise ValueError(f"{current}: link escapes HTML root: {href}") from None
    return relative, unquote(url.fragment)


def reachable_pages(pages, html):
    visited = set()
    queue = deque(["index.html"])
    while queue:
        current = queue.popleft()
        if current in visited or current not in pages:
            continue
        visited.add(current)
        for href in sorted(pages[current].toctree):
            target = local_target(current, href, html)
            if target:
                queue.append(target[0])
    return visited


def inspect_links(pages, html):
    problems = []
    checked = 0
    for current, page in pages.items():
        for href in sorted(page.links):
            try:
                resolved = local_target(current, href, html)
            except ValueError as error:
                problems.append(str(error))
                continue
            if resolved is None:
                continue
            checked += 1
            target, anchor = resolved
            if not (html / target).is_file() or (anchor and target in pages and anchor not in pages[target].anchors):
                problems.append(f"{current}: broken link {href}")
    return checked, problems


def check_inventory(coverage, html):
    html = html.resolve()
    pages = load_pages(html)
    with (html / "objects.inv").open("rb") as source:
        inventory = InventoryFile.load(source, "", lambda _, location: location)
    checked_links, errors = inspect_links(pages, html)
    reachable = reachable_pages(pages, html)
    for filename in ("index.html", "overview.html", "installation.html", "api_guide.html",
                     "known_limitations.html", "resources.html", "autoapi/index.html"):
        if filename not in reachable:
            errors.append(f"{filename}: unreachable from the toctree")
    for filename in ("search.html", "searchindex.js"):
        if not (html / filename).is_file():
            errors.append(f"{filename}: missing Sphinx search output")

    rows = []
    for source, name, module in expected_entries(coverage):
        kind = source["kind"]
        found = [(role, inventory.get(role, {}).get(name)) for role in sorted(DOMAIN_TYPES[kind])]
        registrations = [(role, item) for role, item in found if item]
        role = uri = ""
        anchor_ok = signature = body = False
        reason = ""
        is_dev = module == "radonpy.dev" or module.startswith("radonpy.dev.")
        if len(registrations) != 1:
            reason = "Expected one canonical Python-domain registration"
        else:
            role, record = registrations[0]
            uri = record.uri
            path, anchor = local_target("index.html", uri, html)
            page = pages.get(path)
            anchor_ok = bool(page and anchor in page.anchors)
            canonical = f"autoapi/{module.replace('.', '/')}/index.html"
            if kind == "module":
                signature = anchor_ok
                body = bool(page and anchor in page.module_bodies)
            elif page and anchor in page.entries:
                entry = page.entries[anchor]
                signature, body = entry.signature, entry.body
            if path != canonical:
                reason = f"Expected the defining page {canonical}"
            elif path not in reachable:
                reason = "Defining page is unreachable from the toctree"
            elif not (anchor_ok and signature and body):
                reason = "Missing HTML anchor, signature or docstring body"
            elif kind == "module" and is_dev and not page.experimental:
                reason = "Missing experimental notice"
            elif role == "py:property":
                reason = "Property rendered from a decorated method"
            elif role == "py:exception":
                reason = "Exception rendered from a class"
        rendered = anchor_ok and signature and body and (
            not reason or role in {"py:property", "py:exception"} and reason.startswith(("Property", "Exception"))
        )
        if not rendered:
            errors.append(f"{name}: {reason}")
        rows.append({
            "source_path": source["path"], "qualified_name": source["qualified_name"], "kind": kind,
            "is_development": is_dev, "expected_fqn": name, "rendered": rendered,
            "inventory_type": role, "html_uri": uri, "anchor_exists": anchor_ok, "signature": signature,
            "docstring_body": body, "disposition": "rendered" if rendered else "missing", "reason": reason,
        })
    return rows, checked_links, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        rows, checked, errors = check_inventory(args.coverage, args.html)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    if not rows:
        parser.exit(1, "No API candidates found in the coverage file.\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    counts = Counter("module" if row["kind"] == "module" else "dev" if row["is_development"] else "non-dev"
                     for row in rows if row["rendered"])
    print(f"Rendered modules: {counts['module']}; non-dev candidates: {counts['non-dev']}; "
          f"dev candidates: {counts['dev']}; local links checked: {checked}")
    for error in errors:
        print(error)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
