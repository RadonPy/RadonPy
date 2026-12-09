"""Tests for the documentation acceptance checks."""

import csv
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import warnings
from unittest.mock import patch
import zlib

import yaml

from check_api_inventory import check_inventory, expected_entries, local_target, module_name
from check_docs import RadonPyImportGuard, check_audit
from check_numpydoc import classify
from check_source_integrity import NORMAL_LABEL, RAW_LABEL, RAW_PATH, inspect_sources, package_difference, workspace_manifest


class DocsChecks(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def write(self, path, content):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def coverage(self, records):
        path = self.root / "coverage.csv"
        fields = ("path", "qualified_name", "kind", "visibility",
                  "has_docstring", "structural_status", "default_mismatch")
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(records)
        return path

    def test_expected_names_and_duplicate(self):
        self.assertEqual(module_name("radonpy/__init__.py"), "radonpy")
        self.assertEqual(module_name("radonpy/sim/preset/__init__.py"), "radonpy.sim.preset")
        names = [{"path": f"radonpy/sim/preset/{module}.py", "qualified_name": "Example.run",
                  "kind": "method", "visibility": "public"} for module in ("ef_dp", "elong")]
        names.append({"path": "radonpy/dev/example.py", "qualified_name": "Example",
                      "kind": "class", "visibility": "public"})
        self.assertEqual([name for _, name, _ in expected_entries(self.coverage(names))],
                         ["radonpy.sim.preset.ef_dp.Example.run", "radonpy.sim.preset.elong.Example.run",
                          "radonpy.dev.example.Example"])
        with self.assertRaisesRegex(ValueError, "Multiple audited definitions"):
            list(expected_entries(self.coverage(names + [names[0]])))

    def test_missing_registered_anchor_or_docstring(self):
        page = "autoapi/radonpy/demo/index.html"
        self.write("index.html", f'<div class="toctree-wrapper"><a href="{page}">Demo</a></div>')
        self.write(page, '<dl class="py function"><dt id="radonpy.demo.run">'
                         '<span class="sig-name">run</span></dt><dd><p>Run it.</p></dd></dl>')
        coverage = self.coverage([{"path": "radonpy/demo.py", "qualified_name": "run",
                                   "kind": "function", "visibility": "public"}])
        header = (b"# Sphinx inventory version 2\n# Project: Demo\n# Version: 1.0\n"
                  b"# The remainder of this file is compressed using zlib.\n")
        inventory = self.root / "objects.inv"
        inventory.write_bytes(header + zlib.compress(
            f"radonpy.demo.run py:function 1 {page}#$ -\n".encode()
        ))
        rows, _, _ = check_inventory(coverage, self.root)
        self.assertTrue(rows[0]["rendered"])
        self.write(page, '<dl class="py function"><dt id="wrong"><span class="sig-name">run</span></dt></dl>')
        rows, _, errors = check_inventory(coverage, self.root)
        self.assertFalse(rows[0]["rendered"])
        self.assertIn("radonpy.demo.run: Missing HTML anchor, signature or docstring body", errors)
        inventory.write_bytes(header + zlib.compress(b""))
        rows, _, _ = check_inventory(coverage, self.root)
        self.assertIn("Expected one canonical", rows[0]["reason"])

    def test_local_url_resolution(self):
        self.assertEqual(local_target("sub/index.html", "../que%20ry.html?q=x#m%20n", self.root),
                         ("que ry.html", "m n"))
        self.assertIsNone(local_target("index.html", "https://example.test/guide", self.root))
        with self.assertRaises(ValueError):
            local_target("index.html", "../outside.html", self.root)

    def test_missing_internal_link_target(self):
        from check_api_inventory import inspect_links, load_pages

        self.write("index.html", '<a href="missing.html#target">Guide</a>')
        checked, errors = inspect_links(load_pages(self.root), self.root)
        self.assertEqual(checked, 1)
        self.assertTrue(any("missing.html" in error for error in errors))

    def test_read_the_docs_and_workflow_contract(self):
        repo = Path(__file__).resolve().parents[2]
        config = yaml.safe_load((repo / ".readthedocs.yaml").read_text(encoding="utf-8"))
        self.assertEqual(config, {
            "version": 2,
            "build": {"os": "ubuntu-24.04", "tools": {"python": "3.12"}},
            "python": {"install": [{"requirements": "docs/requirements.txt"}]},
            "sphinx": {"configuration": "docs/source/conf.py", "builder": "html", "fail_on_warning": True},
        })
        self.assertTrue((repo / config["sphinx"]["configuration"]).is_file())
        self.assertTrue((repo / config["python"]["install"][0]["requirements"]).is_file())
        workflow = yaml.load((repo / ".github/workflows/docs.yml").read_text(encoding="utf-8"),
                             Loader=yaml.BaseLoader)
        self.assertIn("workflow_dispatch", workflow["on"])
        for event in ("pull_request", "push"):
            self.assertIn(".readthedocs.yaml", workflow["on"][event]["paths"])

    def test_audit_thresholds(self):
        failures = check_audit(self.coverage([{
            "path": "radonpy/demo.py", "qualified_name": "run", "kind": "function", "visibility": "public",
            "has_docstring": "True", "structural_status": "complete", "default_mismatch": '["mode"]',
        }]))
        self.assertTrue(any("Unexpected API counts" in problem for problem in failures))
        self.assertTrue(any("failed coverage, structure or default" in problem for problem in failures))

    def test_numpydoc_rules(self):
        row = {"visibility": "public", "parameter_source": "", "returns_required": "Returns"}
        self.assertEqual(classify("PR04", row, "Missing type")[0], "required")
        self.assertEqual(classify("RT03", row, "Missing description")[0], "required")
        self.assertEqual(classify("EX01", row, "No example")[0], "style")
        self.assertEqual(classify("GL08", None, "No docstring")[0], "scope")
        self.assertEqual(classify("PR01", {
            "visibility": "constructor", "parameter_source": "C", "structural_status": "complete",
            "signature": [{"name": "x"}],
        }, "Parameters {'x'} not documented")[0], "false_positive")

    def test_scope_and_raw_exception(self):
        before = self.write("before/radonpy/a.py", 'def f(x):\n    """Old."""\n    return x\n')
        after = self.write("after/radonpy/a.py", 'def f(x):\n    """New."""\n    return x\n')
        self.assertFalse(package_difference(before, after, "radonpy/a.py"))
        for content in (
            'def f(x=0):\n    """New."""\n    return x\n',
            'def f(x):\n    """New."""\n    return 1\n',
            'def f(x):\n    """New."""\n    return x  # comment\n',
        ):
            after.write_text(content, encoding="utf-8")
            self.assertTrue(package_difference(before, after, "radonpy/a.py"))
        before.write_bytes(NORMAL_LABEL + b"\n")
        after.write_bytes(RAW_LABEL + b"\n")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            self.assertFalse(package_difference(before, after, RAW_PATH))
            self.assertTrue(package_difference(before, after, "radonpy/a.py"))
        self.write("after/radonpy/a.py", NORMAL_LABEL.decode() + "\n")
        self.write("after/tests/test_a.py", "baseline")
        manifest = workspace_manifest(self.root / "after")
        self.write("after/tests/test_a.py", "modified")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            errors, _, _ = inspect_sources(self.root / "before", self.root / "after", manifest)
        self.assertIn("tests/test_a.py: unexpected SHA-256 change", errors)

    def test_import_guard(self):
        with patch.object(sys, "meta_path", [RadonPyImportGuard(), *sys.meta_path]):
            with self.assertRaisesRegex(ImportError, "real import of radonpy"):
                importlib.util.find_spec("radonpy")
            self.assertIsNotNone(importlib.util.find_spec("sphinx"))


if __name__ == "__main__":
    unittest.main()
