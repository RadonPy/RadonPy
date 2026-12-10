"""Exercise docstring audits and the documentation-only comparison."""
import ast
from pathlib import Path
import tempfile
import unittest

from audit_docstrings import audit
from verify_docstring_only import compare


class ToolTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.before = Path(temp.name) / "before"
        self.after = Path(temp.name) / "after"
        for root in (self.before, self.after):
            (root / "radonpy").mkdir(parents=True)

    def source(self, root, code):
        (root / "radonpy/a.py").write_bytes(code)

    def problems(self, before, after):
        self.source(self.before, before)
        self.source(self.after, after)
        return compare(self.before, self.after)[0]

    def test_add_and_replace_docstrings(self):
        old = b'# coding: utf-8\r\nA = 1 # type: ignore[arg-type]\r\ndef f(p=1):\r\n    """Old."""\r\n    return p\r\n'
        new = old.replace(b'A =', b'"""Module."""\r\nA =').replace(b'Old.', 'New Å.'.encode())
        self.assertEqual(self.problems(old, new), [])

    def test_disallowed_changes(self):
        old = b'# header\nA = "constant"\ndef f(p=1):\n    """Old."""\n    return p\n    "not a docstring"\n'
        for start, end in ((b'header', b'changed'), (b'constant', b'different'), (b'p=1', b'p=2'),
                           (b'return p', b'return 1'), (b'not a docstring', b'changed'),
                           (b'\n', b'\r\n')):
            with self.subTest(start=start):
                self.assertTrue(self.problems(old, old.replace(start, end)))

    def test_file_inventory(self):
        self.assertFalse(self.problems(b'A = 1', b'A = 1'))
        (self.after / 'radonpy/added.py').touch()
        (self.after / 'radonpy/a.py').unlink()
        self.assertEqual(len(compare(self.before, self.after)[0]), 2)

    def test_allow_modified_requires_an_exact_existing_path(self):
        self.assertFalse(self.problems(b'A = 1', b'A = 1'))
        allowed = "tests/test_one.py"
        other = "tests/test_two.py"
        for root, content in ((self.before, b"old"), (self.after, b"edited")):
            (root / "tests").mkdir()
            (root / allowed).write_bytes(content)
            (root / other).write_bytes(b"same")
        self.assertTrue(compare(self.before, self.after)[0])
        self.assertEqual(compare(self.before, self.after, [allowed])[0], [])
        self.assertTrue(compare(self.before, self.after, ["tests/*"])[0])
        (self.after / other).write_bytes(b"unexpected change")
        self.assertTrue(compare(self.before, self.after, [allowed])[0])
        (self.after / allowed).unlink()
        self.assertIn(f"{allowed}: missing file", compare(self.before, self.after, [allowed])[0])
        self.source(self.after, b'A = 2')
        self.assertIn("radonpy/a.py: normalized AST changed",
                      compare(self.before, self.after, ["radonpy/a.py"])[0])

    def test_ast_inventory_and_signatures(self):
        self.source(self.after, b'''if True:
    class C:
        """Initialize C.

        Parameters
        ----------
        x : int
            Value.
        """
        def __init__(self, x, /):
            """Initialize using the class docstring."""
        def helper(self, **kwargs):
            """Call a helper."""
            def local():
                return 2
            local()
else:
    class C:
        def helper(self):
            yield 1
''')
        rows = list(audit(self.after))
        method = next(row for row in rows if row['visibility'] == 'constructor')
        self.assertEqual(method['signature'][0]['kind'], 'posonly')
        self.assertEqual(method['parameter_source'], 'C')
        self.assertEqual(method['structural_status'], 'complete')
        helpers = [row for row in rows if row['qualified_name'] == 'C.helper']
        self.assertEqual([row['occurrence'] for row in helpers], [1, 2])
        self.assertEqual(helpers[0]['missing_parameters'], ['kwargs'])
        self.assertEqual(helpers[0]['returns_required'], '')
        self.assertEqual(helpers[1]['returns_required'], 'Yields')
        self.assertEqual(len(rows), 6)

    def test_literal_defaults(self):
        self.source(self.after, b'''def f(a=1e3, b=1000, *, mode="green", off=False, absent=None, **kwargs):
    """Check arguments.

    Parameters
    ----------
    a, b : float, default=1000
        Numbers in different notations.
    mode : str
        Color mode. Default is
        ``"green"``.
    off : bool
        Toggle. Default 0.
    absent : object, default None
        Optional value.
    **kwargs : dict
        Forward the options. Default is ``999``.
    """
''')
        row = list(audit(self.after))[1]
        self.assertEqual(row['structural_status'], 'complete')
        self.assertEqual(row['default_checked'], ['a', 'b', 'mode', 'absent'])
        self.assertEqual(row['default_mismatch'], [{'parameter': 'off', 'signature': 'False', 'documented': ['0.']}])
        self.assertEqual(row['default_unchecked'], [])
        self.assertEqual(row['default_undocumented'], [])

    def test_constructor_defaults_and_containers(self):
        self.source(self.after, b'''class C:
    """Initialize C.

    Parameters
    ----------
    x : dict
        Options. Default is ``{"a": [True,
        1000.0], "b": ("hi", None)}``.
    y : list, default [1, False]
        Flags.
    """
    def __init__(self, x={"b": ("hi", None), "a": [True, 1e3]}, y=[1, 0]):
        """Initialize using the class docstring."""
''')
        cls, ctor = list(audit(self.after))[1:]
        for row in (cls, ctor):
            self.assertEqual(row['default_checked'], ['x'])
            self.assertEqual([item['parameter'] for item in row['default_mismatch']], ['y'])
            self.assertEqual(row['structural_status'], 'complete')
        self.assertEqual(ctor['parameter_source'], 'C')

    def test_dynamic_ambiguous_and_undocumented_defaults(self):
        self.source(self.after, b'''def f(required, a=np.array([1]), b=FLAG, c=2, d=3, e=4, f=5):
    """Describe defaults without importing or calling their expressions.

    Parameters
    ----------
    required : int
        Required value. Default is ``2``.
    a : object
        Vector. Default is ``np.array([1])``.
    b : object
        Option. Default is ``1``.
    c : int
        Count. Default is 1 + 2.
    d : int
        Count. Default depends on the mode.
    e : int
        No explicit value is documented.
    f : int
        Count. Default is ``6``.
    """
''')
        row = list(audit(self.after))[1]
        self.assertEqual(row['structural_status'], 'complete')
        self.assertEqual(row['default_checked'], [])
        self.assertEqual([item['parameter'] for item in row['default_mismatch']], ['required', 'f'])
        self.assertEqual([item['parameter'] for item in row['default_unchecked']], ['a', 'b', 'c', 'd'])
        self.assertEqual(row['default_undocumented'], ['e'])


if __name__ == "__main__":
    unittest.main()
