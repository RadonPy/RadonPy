# Documentation QA data

These files are the public inputs for the documentation checks. Each CSV is
UTF-8. Preserve unique row keys, configured states and their meanings when you
update a record.

| File | Row key | Evidence |
| --- | --- | --- |
| `example_matrix.csv` | Example ID | Human-readable scope and result of the example check. A successful dependency solve records a dry run. |
| `backend_matrix.csv` | Feature and backend | Human-readable implementation conditions and observed validation. Conditions agree with the public backend comparison. |
| `protocols.csv` | Stage and parameter | Source locations distinguish library defaults, AutoMD settings and Guide recommendations. |
| `environment_matrix.csv` | Environment ID | Human-readable observations for the specified versions and builds. Install/preflight and smoke states are separate. |
| `tutorial_matrix.csv` | Tutorial, stage, material, backend and mode | Machine-checked evidence references and tutorial status, indexed by the configured catalog. |

The tutorial matrix tracks implementation, static checks, execution, scientific
validation and reference availability independently. A historical CPU smoke
result applies to its recorded engine, source and test conditions. A source hash
identifies the code used for that run. Older records that lack a source hash
retain that uncertainty. Historical failures reflect the indicated environment
and scope.

Each completed execution claim points to `evidence/<file>.json#<key>`, relative
to this directory. The included JSON files contain only the adopted smoke
records, with the registered tutorial, stage, material, backend, mode, command,
duration, exit code, scope and limits. Detailed logs, superseded attempts and
raw engine artifacts remain with maintainers. These records document past
observations and are independent of today's build and test results. In
particular, the PE Green–Kubo CPU run is recorded against its original source
hash. That run used the INTEL-disabled path, and later source edits did not
change its recorded identity.

When updating a tutorial, keep the row, the lesson and notebook validation
notes, and the downloadable `tutorial_status.json` synchronized. Use the
[artifact contract](artifact_contract.md) to register reviewed production
evidence or available reference datasets. Preserve stage-level distinctions
when only some results are available. The reference data manifest currently
registers an empty list. See [build and maintenance instructions](../README.md)
for local checks.
