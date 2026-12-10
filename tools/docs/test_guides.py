"""Exercise common failures in the public guide checks."""

import ast
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from check_guides import EXAMPLES_DIR, guide_paths, parse_python, validate_examples, validate_notebook
from qa_paths import EXAMPLE_MATRIX

ROOT = Path(__file__).resolve().parents[2]


class GuideChecks(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "docs/source"
        shutil.copytree(ROOT / "docs/source", self.source,
                        ignore=shutil.ignore_patterns("autoapi"))
        shutil.copytree(ROOT / EXAMPLES_DIR, self.root / EXAMPLES_DIR)
        matrix = self.root / EXAMPLE_MATRIX
        matrix.parent.mkdir()
        shutil.copyfile(ROOT / EXAMPLE_MATRIX, matrix)
        self.matrix = matrix

    def test_required_example_download(self):
        page = self.source / "getting_started/first_md_lammps.md"
        text = page.read_text(encoding="utf-8").replace("first_md_lammps.ipynb", "missing.ipynb")
        page.write_text(text, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing script include"):
            validate_examples(self.root)

    def test_invalid_notebook_outputs_or_json(self):
        path = self.root / EXAMPLES_DIR / "first_structure.ipynb"
        script = ast.parse("def run_structure(output_dir='runs'): pass")
        data = json.loads(path.read_text(encoding="utf-8"))
        data["cells"][1]["outputs"] = [{"output_type": "stream"}]
        path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "must be cleared"):
            validate_notebook(path, script, "run_structure")
        path.write_text("{", encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError):
            validate_notebook(path, script, "run_structure")

    def test_missing_or_invalid_example_matrix(self):
        valid = self.matrix.read_text(encoding="utf-8")
        self.matrix.unlink()
        with self.assertRaises(FileNotFoundError):
            validate_examples(self.root)
        self.matrix.write_text(valid.replace("example_id,", "bad_id,", 1), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unexpected columns"):
            validate_examples(self.root)
        lines = valid.splitlines()
        self.matrix.write_text(valid + lines[1] + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing or unregistered examples"):
            validate_examples(self.root)

    def test_unregistered_example_and_missing_page(self):
        with self.matrix.open(encoding="utf-8", newline="") as source:
            rows = list(csv.reader(source))
        with self.matrix.open("w", encoding="utf-8", newline="") as output:
            csv.writer(output).writerows(rows[:-1])
        with self.assertRaisesRegex(ValueError, "missing or unregistered examples"):
            validate_examples(self.root)
        (self.source / "getting_started/index.md").unlink()
        with self.assertRaises(FileNotFoundError):
            guide_paths(self.root)

    def test_python_39_and_matching_call(self):
        with self.assertRaises(SyntaxError):
            parse_python("match n:\n    case 0: pass\n", "bad.py")
        path = self.root / EXAMPLES_DIR / "first_structure.ipynb"
        path.write_text(path.read_text(encoding="utf-8").replace("run_structure(output_dir=", "run_structure(engine="), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "same defaults"):
            validate_notebook(path, ast.parse("def run_structure(output_dir='runs'): pass"), "run_structure")
