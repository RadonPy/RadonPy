# Local run and reference artifact contract

## Local runs

Each tutorial creates a unique directory beneath `runs/<material>/<mode>/<tutorial>-<stage>-<suffix>/`. `work/` retains engine inputs and native outputs, `save/` contains molecular JSON and `analyze/` contains actual analysis tables or diagnostics. The upstream and downstream runs are distinct. Explicit GROMACS native resume uses the original work directory and intentionally updates its native checkpoint output.

Schema 1 of `run_manifest.json` records tutorial and run IDs, stage, mode, material, creation time, seed, actual model details where applicable, parent ID and manifest hash, RadonPy version and package source hash, stage settings and status. Artifact entries record a relative path, role, byte size and SHA-256. The producing run records the diagnostics and actual analysis bounds. `running` or `failed` is not eligible for normal data reuse. A validated artifact cannot escape its run root. A downstream workflow independently checks the expected artifact role, native format, geometry, matching model and relevant scientific gate. Short-run values are diagnostics.

## Reference datasets

`docs/examples/reference_data/manifest.json` has schema 1 and an empty `datasets` list. Each future dataset must include the following fields:

| Keys | Required information |
| --- | --- |
| dataset_id, material, model, tutorial_ids, stage | Stable identifier, repeat SMILES, terminal preparation, actual DP, chain count, sequence/composition and tacticity |
| run_id, lineage, generated_at, radonpy, engine | Original and parent runs, timestamp, source SHA/revision and version, engine version/build/precision |
| runtime, conditions, units, analysis_window | Resources, force field, charge and QM methods, temperature, pressure, seed, replicate, actual schedule and analysis window |
| execution_validation, scientific_validation, diagnostics | Independently reviewed execution and science status, including any failed quality gates |
| provenance, license, files | Data origin, license/publication permission, file metadata for all selected assets |

Each file entry uses `path` relative to the reference manifest, `role`, `size`, `sha256`, and applicable media type and units. Supported roles are property_table and convergence_table (UTF-8 CSV), analysis_plot (PNG), diagnostic_text (UTF-8 TXT) and optional_molecule_json. Keep paths inside the dataset tree, without traversal, symbolic links, absolute local paths or private information. QA rejects unregistered files and enforces a 10 MiB limit per referenced file. Reject archives, pickle, raw engine logs, trajectories, checkpoints and restarts. Validate numeric CSV units and quality flags before publication. Save numeric data before making a figure when reproducibility requires the curve. Never extract substitute values from a rendered image.

Future layout may use `<dataset_id>/analyze/` and `<dataset_id>/molecules/`. Add only actual reviewed output files and hashes. Any reusable JSON needs compatibility and model verification. A reference CSV or PNG cannot supply enough input for a fresh calculation or unrelated analysis window. No tutorial needs reference data to run.

## Artifact lineage and AutoMD copy-resume

Schema 1 also permits a `lineage` array. Each consumed registered artifact records its producer tutorial, run ID, stage, manifest SHA-256, artifact role and SHA-256, and the RadonPy identity. All tutorial inputs use the same source identity algorithm over the names and content hashes of sorted package Python files. S06/index in Scientific mode checks S06/static optical JSON with the repeat-mass definition and equilibrated S02/G01 density against the saved properties. S07/field accepts a static index with qualified density lineage in Scientific mode. Properties-only density reports cannot supply the structure and trajectories required by other tutorials.

A01's `--resume-from` points to the old `work/<DBID>` directory. Use `--mode scientific --launch` for a single material. The source manifest is two levels above the DBID. Resume verifies the exact DBID, selected engine, stage, recipe, source identity, batch record, plan, CSV identity, native files and the latest equilibrium snapshot. It never accepts a running source. It accepts a failed source only with recorded completed EQ, a verified matching checkpoint and a downstream failure record. The original checkpoint and CSV remain in place. The copied CSV changes only the DBID; the batch records old and new identities, hashes and actual stage dispositions. GROMACS native checkpoint continuation still has its own original-path contract.

## Scientific validation and reference results

Update the corresponding stage-mode row in `tutorial_matrix.csv`. Resolve
`scientific_evidence` relative to this QA directory under
`evidence/scientific/<name>.json`. Scientific evidence uses schema 1 and kind
`scientific_validation`. Match the tutorial, stage, material and scientific
mode to the row. Record the RadonPy version and source SHA-256 and the engine
name, version and build.

For PASS, PARTIAL or FAIL, record a production execution with `dry_run: false`,
its exit code, run ID and source identity, and its run manifest. The manifest
and primary measurement entries resolve relative to `evidence/scientific/`
and are verified by path, byte size and SHA-256. Identify the actual conditions,
analysis bounds, validation method, limitations, review and quality criteria.
PASS requires successful production execution, an accepted review and all
required quality checks. PARTIAL and FAIL record unmet criteria. BLOCKED
records the reason. Leave the scientific evidence field empty for NOT_RUN or
NOT_APPLICABLE.

For an AVAILABLE reference result, register space-separated dataset IDs in
`reference_dataset_ids` and matching records in the reference manifest.
Scientific PASS for a dataset requires a tutorial row with scientific PASS,
dataset execution validation PASS, and the same run ID, source identity and
engine name, version and build as the scientific evidence. A reviewed dataset
with incomplete scientific validation can be published with its actual status.

List the dataset ID, material, stage and validation status on the reference
results page, with a Sphinx download for each registered file. Use
`validation_notes()` and `stage_statuses()` in
`tools/docs/check_tutorials.py` to update the lesson page, notebook and
`tutorial_status.json` from the stage-mode rows. The checker compares the
published displays, machine-readable status, referenced files and manifest.
