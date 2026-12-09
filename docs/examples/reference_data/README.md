# Optional reference results

No datasets are provided. Future additions go under a stable dataset identifier and use the [artifact contract](../../phase3_2/ARTIFACT_CONTRACT.md). Local tutorials do not depend on this directory. Only review-approved lightweight analysis results and selected molecule JSON belong here.

For a new dataset, use a scientific stage-mode row with a matching material, tutorial and stage. Fill `reference_dataset_ids` and set `reference_status` to AVAILABLE. Register every file by size and SHA-256, add its Sphinx download to the reference-results page and label the validation status beside the dataset ID. An available result can still have PARTIAL or NOT_RUN scientific validation. The tutorial checker compares the manifest, matrix, page and Notebook displays, and CLI status file. Scientific validation evidence is registered separately from the lightweight reference results.
