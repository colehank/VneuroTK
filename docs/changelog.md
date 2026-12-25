# Changelog

Release notes are maintained in versioned source files to avoid two changelogs drifting apart.

## 0.0.2 — HDF5 schema v2, overlapping trials, workflow APIs, and lazy vision pipeline

This release upgrades trial representation to compact `trial_stim_ids` and interval arrays (HDF5 schema v2 with full v0/v1 read compatibility) with native overlapping continuous trials, adds research workflow helpers (`BaseData.from_mne`, `select_trials`, `pick_channels`, `to_epochs`, `to_patterns`, `average_by_stimulus`) and explicit `unit` selection, hardens typed scalar IDs across containers, accelerates lazy vision extraction (`hook_transform`, `output_dtype`, `bfloat16`, `AutoConfig.model_type` routing, `VisionData.filter`/`get_array`), and fixes visualization onset coloring and interval rendering.

Read the canonical [`CHANGELOG/0.0.2.md`](https://github.com/colehank/VneuroTK/blob/main/CHANGELOG/0.0.2.md) for the complete highlights and stability notice.

## 0.0.1 — Initial alpha release

VneuroTK's first release introduced neural-data containers and trial alignment, lazy recording loaders, versioned HDF5 persistence, DNN vision extraction through multiple backends, verified NOD-MEG and MonkeyVision sample downloads, capability-gated tests, and Python 3.11–3.14 packaging.

Read the canonical [`CHANGELOG/0.0.1.md`](https://github.com/colehank/VneuroTK/blob/main/CHANGELOG/0.0.1.md) for the complete highlights and stability notice.
