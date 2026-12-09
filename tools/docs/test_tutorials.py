"""Exercise public tutorial contracts without importing scientific packages."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from check_tutorials import (CATALOG, HEADERS, check, check_dataset_rows, check_files,
                             check_guide_tables, check_html, check_reference, csv_rows,
                             evidence_for, parse_python, science_for, validation_notes, verify_matrix)
from qa_paths import ARTIFACT_CONTRACT, BACKEND_MATRIX, ENVIRONMENT_MATRIX, PROTOCOLS, QA, TUTORIAL_MATRIX


ROOT = Path(__file__).resolve().parents[2]


class TutorialChecks(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = self.root / "docs/examples/reference_data"
        self.data.mkdir(parents=True)
        (self.data / "README.md").write_text("Not available", encoding="utf-8")
        self.manifest = self.data / "manifest.json"
        self.manifest.write_text('{"schema_version":1,"datasets":[]}', encoding="utf-8")

    def test_empty_and_missing_reference(self):
        check_reference(self.root)
        self.manifest.unlink()
        with self.assertRaises(FileNotFoundError):
            check_reference(self.root)

    def test_bad_reference_hash_and_parent_path(self):
        path = self.data / "property.csv"
        data = b"value\n1\n"
        path.write_bytes(data)
        metadata = dict.fromkeys(
            "dataset_id material model tutorial_ids stage run_id lineage generated_at radonpy engine runtime "
            "conditions units analysis_window execution_validation scientific_validation diagnostics provenance license".split(),
            "test")
        metadata.update(dataset_id="test", material="PE", tutorial_ids=["S03"], stage="mp",
                        radonpy={"version": "test", "source_sha256": "3"*64},
                        engine={"name": "lammps", "version": "test", "build": "CPU"},
                        execution_validation="PASS", scientific_validation="PARTIAL")
        entry = {"path": path.name, "role": "property_table", "sha256": hashlib.sha256(data).hexdigest(),
                 "size": len(data)}
        metadata["files"] = [entry]

        def save():
            self.manifest.write_text(json.dumps({"schema_version": 1, "datasets": [metadata]}), encoding="utf-8")

        save()
        check_reference(self.root)
        entry["sha256"] = "0"*64
        save()
        with self.assertRaisesRegex(ValueError, "hash or size"):
            check_reference(self.root)
        entry["path"] = "../outside.csv"
        save()
        with self.assertRaisesRegex(ValueError, "outside"):
            check_reference(self.root)

    def test_duplicate_row_and_invalid_status(self):
        table = self.root / TUTORIAL_MATRIX
        table.parent.mkdir()
        with (ROOT / TUTORIAL_MATRIX).open(encoding="utf-8", newline="") as stream:
            source = next(csv.DictReader(stream))

        def write(rows):
            with table.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, HEADERS)
                writer.writeheader()
                writer.writerows(rows)

        write([source, source])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            csv_rows(table, HEADERS, HEADERS[:5])
        write([dict(source, mode="invalid")])
        with self.assertRaisesRegex(ValueError, "Invalid stage, backend, mode or material"):
            verify_matrix(self.root)
        write([dict(source, scientific_status="PASS")])
        with self.assertRaisesRegex(ValueError, "Missing dedicated scientific evidence"):
            verify_matrix(self.root)
        with self.assertRaisesRegex(ValueError, "Missing execution evidence"):
            evidence_for(self.root, dict(source, execution_status="PASS", evidence=""))

    def test_missing_tutorial_matrix_and_row(self):
        with self.assertRaises(FileNotFoundError):
            verify_matrix(self.root)
        shutil.copytree(ROOT / QA, self.root / QA)
        matrix = self.root / TUTORIAL_MATRIX
        records = matrix.read_text(encoding="utf-8").splitlines(keepends=True)
        matrix.write_text("".join(records[:-1]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "stage or mode is missing"):
            verify_matrix(self.root)

    def test_smoke_evidence_required_and_bound_to_registered_run(self):
        row = next(row for row in verify_matrix(ROOT) if row["execution_status"] == "PARTIAL")
        filename, key = row["evidence"].split("#", 1)
        path = self.root / QA / filename
        path.parent.mkdir(parents=True)
        original = json.loads((ROOT / QA / filename).read_text(encoding="utf-8"))[key]
        with self.assertRaises(FileNotFoundError):
            evidence_for(self.root, row)
        path.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Missing execution evidence key"):
            evidence_for(self.root, row)
        for field in ("substage", "material", "backend", "mode", "exit_code"):
            with self.subTest(field=field):
                changed = dict(original, **{field: 1 if field == "exit_code" else "different"})
                path.write_text(json.dumps({key: changed}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "does not match"):
                    evidence_for(self.root, row)
        path.write_text(json.dumps({key: original}), encoding="utf-8")
        evidence_for(self.root, row)
        for updates, message in (
            ({"evidence": ""}, "Missing execution evidence"),
            ({"coverage": ""}, "Missing execution evidence"),
            ({"limitation": ""}, "Missing execution limitation"),
            ({"execution_status": "FAIL"}, "does not match"),
            ({"evidence": f"evidence/../elsewhere.json#{key}"}, "outside"),
        ):
            with self.subTest(updates=updates), self.assertRaisesRegex(ValueError, message):
                evidence_for(self.root, dict(row, **updates))

    def copy_public_inputs(self):
        for directory in (QA, Path("docs/source"), Path("docs/examples/tutorials")):
            shutil.copytree(ROOT / directory, self.root / directory,
                            ignore=shutil.ignore_patterns("autoapi", "__pycache__", "runs"))

    def test_public_qa_works_without_local_records_or_scientific_evidence(self):
        self.copy_public_inputs()
        check(self.root)
        (self.root / ARTIFACT_CONTRACT).unlink()
        with self.assertRaisesRegex(ValueError, "Missing artifact contract"):
            check(self.root)

    def test_public_guide_table_mutations(self):
        self.copy_public_inputs()
        check_guide_tables(self.root)
        for name, valid, invalid, result in (
            (BACKEND_MATRIX, "force-field and stage dependent", "Unknown preset", "Backend guide"),
            (PROTOCOLS, "7 triples; 1 fs; 5 million production steps", "Invalid schedule", "protocol anchors"),
            (ENVIRONMENT_MATRIX, ",PASS,PASS,", ",UNKNOWN,PASS,", "environment validation status"),
        ):
            with self.subTest(matrix=name):
                path = self.root / name
                source = path.read_text(encoding="utf-8")
                self.assertIn(valid, source)
                path.write_text(source.replace(valid, invalid, 1), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, result):
                    check_guide_tables(self.root)
                path.write_text(source, encoding="utf-8")

    def test_future_science_and_reference_contract(self):
        row = next(row for row in verify_matrix(ROOT)
                   if (row["tutorial_id"], row["substage"], row["mode"]) == ("S03", "gk", "scientific"))
        row.update(execution_status="PASS", scientific_status="PASS", reference_status="AVAILABLE",
                   scientific_evidence="evidence/scientific/test.json", reference_dataset_ids="gk-pe")
        base = self.root / QA / "evidence/scientific"
        base.mkdir(parents=True)
        evidence = base / "test.json"
        sample = b"window,value\n1,0.1\n"
        (base / "samples.csv").write_bytes(sample)
        files = [dict(path="samples.csv", sha256=hashlib.sha256(sample).hexdigest(), size=len(sample))]
        identity = {"version": "1.0-test", "source_sha256": "a"*64}
        engine = dict(name="lammps", version="test", build="CPU")
        run = base / "run_manifest.json"
        run.write_text(json.dumps(dict(schema_version=1, run_id="fixture", tutorial_id="S03",
                                       stage="gk", mode="scientific", material="PE", status="complete",
                                       radonpy=identity, settings={"backend": "lammps"})), encoding="utf-8")
        manifest = dict(path=run.name, size=run.stat().st_size,
                        sha256=hashlib.sha256(run.read_bytes()).hexdigest())
        data = dict(schema_version=1, kind="scientific_validation", tutorial_id="S03", substage="gk",
                    material="PE", mode="scientific", status="PASS", radonpy=identity, engine=engine,
                    conditions={"temp_K": 300}, analysis_window={"start": 100, "stop": 200}, method="test method",
                    limitations=["fixture"], review={"decision": "accepted", "reviewer": "fixture reviewer"},
                    execution=dict(kind="production", dry_run=False, exit_code=0, radonpy=identity, run_id="fixture", manifest=manifest),
                    quality=[dict(criterion="criterion", passed=True, observed="fixture", artifact="samples.csv")],
                    files=files)
        evidence.write_text(json.dumps(data), encoding="utf-8")
        science_for(self.root, row)
        (self.data / "samples.csv").write_bytes(sample)
        dataset = dict.fromkeys(
            "model run_id lineage generated_at runtime conditions units analysis_window diagnostics provenance license".split(),
            "synthetic fixture")
        dataset.update(dataset_id="gk-pe", material="PE", tutorial_ids=["S03"], stage="gk", run_id="fixture",
                       radonpy=identity, engine=engine, execution_validation="PASS", scientific_validation="PASS",
                       files=[dict(files[0], role="property_table")])
        self.manifest.write_text(json.dumps(dict(schema_version=1, datasets=[dataset])), encoding="utf-8")
        datasets = check_reference(self.root)
        check_dataset_rows(self.root, [row], datasets)

        # A validated dataset cannot be linked to an unvalidated tutorial.
        unvalidated = dict(
            row,
            scientific_status="NOT_RUN",
            scientific_evidence="",
            execution_status="NOT_RUN",
        )

        with self.assertRaisesRegex(ValueError, "scientific PASS requires"):
            check_dataset_rows(self.root, [unvalidated], datasets)

        # An available but scientifically unvalidated dataset is allowed.
        check_dataset_rows(
            self.root,
            [unvalidated],
            {
                "gk-pe": dict(dataset, scientific_validation="NOT_RUN")
            },
        )

        # Scientific PASS must refer to the same successful production run.
        for updates, message in [
            (
                {"run_id": "other-run"},
                "different runs",
            ),
            (
                {"engine": dict(engine, version="other")},
                "different engines",
            ),
            (
                {"execution_validation": "PARTIAL"},
                "scientific PASS requires",
            ),
        ]:
            with self.subTest(updates=updates):
                with self.assertRaisesRegex(ValueError, message):
                    check_dataset_rows(
                        self.root,
                        [row],
                        {"gk-pe": dict(dataset, **updates)},
                    )
            
        mixed = dict(row, substage="mp", scientific_status="NOT_RUN", reference_status="NOT_AVAILABLE",
                     execution_status="NOT_RUN", scientific_evidence="", reference_dataset_ids="")
        notes = validation_notes([row, mixed])
        self.assertIn("gk (PE): execution=PASS, science=PASS, reference=AVAILABLE [gk-pe]", notes[-1])
        self.assertIn("mp (PE): execution=NOT_RUN, science=NOT_RUN, reference=NOT_AVAILABLE", notes[-1])
        bad = [dict(data, kind="smoke"), dict(data, material="PS"), dict(data, substage="mp"),
               dict(data, radonpy=dict(identity, source_sha256="f"*64)),
               dict(data, execution=dict(data["execution"], exit_code=1)),
               dict(data, quality=[dict(data["quality"][0], passed=False)])]
        for sample_data in bad:
            with self.subTest(sample_data=sample_data):
                evidence.write_text(json.dumps(sample_data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    science_for(self.root, row)
        evidence.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not match"):
            check_dataset_rows(self.root, [row], {})
        with self.assertRaisesRegex(ValueError, "different sources"):
            check_dataset_rows(self.root, [row], {"gk-pe": dict(dataset, radonpy=dict(identity, source_sha256="b"*64))})
        with self.assertRaises(FileNotFoundError):
            (self.data / "samples.csv").unlink()
            check_reference(self.root)
        (self.data / "samples.csv").write_bytes(sample)
        dataset["files"][0]["role"] = "checkpoint"
        self.manifest.write_text(json.dumps(dict(schema_version=1, datasets=[dataset])), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Unapproved"):
            check_reference(self.root)

    def test_sources_missing_notebook_helper_and_bad_status(self):
        for folder in ("docs/source/tutorials", "docs/examples/tutorials"):
            shutil.copytree(ROOT / folder, self.root / folder, ignore=shutil.ignore_patterns("__pycache__"))
        records = verify_matrix(ROOT)
        check_files(self.root, records)
        group, stem, _ = CATALOG["B03"]
        nb = self.root / "docs/examples/tutorials" / (stem + ".ipynb")
        original = nb.read_bytes()
        nb.unlink()
        with self.assertRaisesRegex(ValueError, "Missing or unsafe download"):
            check_files(self.root, records)
        nb.write_bytes(original)
        nb.write_text(nb.read_text(encoding="utf-8").replace("Reference results are not yet available.", "Ready."),
                      encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Notebook status"):
            check_files(self.root, records)
        nb.write_bytes(original)
        (self.root / "docs/examples/tutorials/tutorial_common.py").unlink()
        with self.assertRaisesRegex(ValueError, "Missing or unsafe download"):
            check_files(self.root, records)

    def test_missing_toctree_and_python39(self):
        with patch("check_tutorials.load_pages", return_value={}), patch(
            "check_tutorials.reachable_pages", return_value={"index.html"}
        ):
            with self.assertRaisesRegex(ValueError, "Unreachable"):
                check_html(self.root, self.root, {"scientific/equilibration"})
        with self.assertRaises(SyntaxError):
            parse_python("match n:\n    case 0: pass\n", "bad.py")

    def test_notebook_opt_in_and_outputs(self):
        for folder in ("docs/source/tutorials", "docs/examples/tutorials"):
            shutil.copytree(ROOT / folder, self.root / folder, ignore=shutil.ignore_patterns("__pycache__"))
        records = verify_matrix(ROOT)
        nb = self.root / "docs/examples/tutorials/qm_preparation.ipynb"
        original = nb.read_text(encoding="utf-8")
        nb.write_text(original.replace("allow_scientific = False", "allow_scientific = True"),
                      encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "opt-in defaults"):
            check_files(self.root, records)
        data = json.loads(original)
        next(cell for cell in data["cells"] if cell["cell_type"] == "code")["execution_count"] = 1
        nb.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "must be cleared"):
            check_files(self.root, records)

    def test_roundtrip_parameter_and_connectivity_mutation(self):
        script = ROOT / "docs/examples/getting_started/first_structure.py"
        spec = importlib.util.spec_from_file_location("phase32_structure", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        before = {"atoms": [{"AtomicCharge": 0.125}], "connectivity": [(0, 1, "SINGLE", "STEREONONE")]}
        module.assert_round_trip_signature(before, before)
        with self.assertRaisesRegex(RuntimeError, "atoms"):
            module.assert_round_trip_signature(before, dict(before, atoms=[{"AtomicCharge": -0.125}]))
        with self.assertRaisesRegex(RuntimeError, "connectivity"):
            module.assert_round_trip_signature(before, dict(before, connectivity=[(0, 2, "SINGLE", "STEREONONE")]))
