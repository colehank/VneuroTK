# HDF5 recording format

```{warning}
**Pre-alpha schema**

The current writer uses schema 2, but the format is not yet declared stable.
Keep original source data and pin VneuroTK when files are part of a
reproducible workflow.
```

VneuroTK recordings saved by `BaseData.save()` use HDF5. The root attributes
identify the file and select the reader before recording data is interpreted.

## Format header

Schema 2 writers set these root attributes:

| Attribute | Schema 2 value | Purpose |
| --- | --- | --- |
| `vneurotk_format` | `"recording"` | File-type magic. Other values are rejected. |
| `vneurotk_schema_version` | integer `2` | On-disk recording schema version. |
| `writer_version` | package version string | VneuroTK version that wrote the file. |
| `data_mode` | nonempty `"continuous"`, `"epochs"`, or `"patterns"` | Neural/trial layout semantics. |

Readers in this release support schema versions **0 through 2**. A file with
neither `vneurotk_format` nor `vneurotk_schema_version` is treated as historical schema
0. A partial header, wrong magic, malformed version, or version outside the
supported range is rejected rather than guessed.

`writer_version` records provenance rather than selecting the reader, but it is
a required header field for schema 1 and schema 2. Compatibility is determined
by `vneurotk_schema_version`.

## Compatibility policy

Schema 0 is the unversioned format written before the header was introduced.
Its normalization is isolated from the current schema reader. Compatibility
includes:

- dense neural arrays (`neuro`);
- COO neural arrays (`neuro_row`, `neuro_col`, `neuro_data`, plus shape and
  dtype attributes);
- numeric and UTF-8 string stimulus labels;
- the historical `data_mode="continues"` typo, normalized to `"continuous"`;
- historical image entries with `kind="path"`, including relative paths
  resolved from the recording's directory;
- trial arrays, trial metadata, image databases, and visual representations.

Schema 1 files remain fully readable, including dense sample-level `stim_labels`
and `trial` datasets when present. Schema 1 also enforces the same required
header, `data_mode`, and state validation rules as schema 2.

New files are always written as schema 2. Loading a schema-0 or schema-1 file
does not modify it. VneuroTK does not currently provide in-place migration.

## Schema 2 layout

Neural data is stored either as a dense `neuro` dataset or flattened COO
components (`neuro_row`, `neuro_col`, `neuro_data`) selected by the
`neuro_format` root attribute. For 3-D epochs arrays, the writer automatically
selects COO sparse storage when more than 85% of sampled elements are zero
(sampling up to 100,000 elements with a fixed seed).

### Compact trial layout

Schema 2 replaces redundant dense sample-level `stim_labels` and `trial`
arrays on disk with a compact interval representation:

- `trial_stim_ids`: typed scalar sequence of length `n_trials`, written for
  `"continuous"` and `"epochs"` recordings;
- `trial_starts`, `trial_ends`, and `vision_onsets`: compressed 1-D datasets
  when present.

Dense `stim_labels` and `trial` views are materialized lazily on demand in
memory when accessed. Because intervals are stored per trial rather than per
sample, overlapping continuous trials are represented natively without data
loss. Schema 0 and schema 1 files that still contain dense `stim_labels` or
`trial` datasets remain readable.

### Dataset-backed metadata

Recording metadata uses the `neuro_info`, `vision_info`, `trial_info`, and
`trial_meta` groups:

- In `neuro_info`, `vision_info`, and `trial_info`, sequences and arrays
  (such as channel names, stimulus IDs, or per-trial vectors) are stored as
  HDF5 datasets or typed scalar sequences rather than HDF5 attributes. Scalar
  values remain attributes (except `trial_info`, where non-`None` entries are
  written as datasets). This avoids the 64 KiB HDF5 attribute size limit for
  large channel, trial, or stimulus metadata.
- Scalar `neuro_info["shape"]` is stored as an attribute and validated against
  the neural dataset shape on both write and read.

### Images and visual representations

Optional images live under `stimuli_db`; optional extracted features live
under `vision_store`. When saving a recording whose stimulus database is a
`LazyH5Dict` (or a `StimulusSet` wrapping one), entries already encoded as
`image_bytes` (or array data) are passed through raw without decoding and
re-encoding; `path` entries are encoded before writing.

Neural arrays and visual-representation arrays are chunked and gzip-compressed
(level 4) by default so lazy readers can fetch individual datasets efficiently.
Each schema-1 and schema-2 `vision_store/<record>` group also carries an
`extraction_provenance` attribute: deterministic JSON for
`ExtractionProvenance` serialization version 1. It records backend/model and
locally available revision, pretrained state, processor/preprocessing,
selector, dependency versions, dtype/device, VneuroTK writer version, and an
optional stimulus content hash. Provenance is stored per feature record so
subset extraction and overwrite retain the metadata of the array they actually
store. Historical schema-0 visual records have no such attribute and load with
their model ID preserved while unavailable provenance fields are explicitly
`"unknown"`.

`BaseData.save()` accepts `compression`, `compression_opts`, and
`chunk_target_bytes` to change the filter or chunk target, including
`compression=None` to disable compression. Pass `pre_load=True` to
`vneurotk.read()` to materialize neural data eagerly.

## Provenance boundary

The schema records **writer provenance**, not a guarantee that an environment
can be recreated. Root `writer_version` identifies the VneuroTK writer. Each
vision record's `extraction_provenance` captures locally discoverable backend,
model, preprocessing, selector, dependency, dtype, and device metadata plus an
optional caller-supplied stimulus digest. Unknown values remain `"unknown"`.
VneuroTK does not fetch registry metadata, hash stimuli, or embed model weights
while saving. Callers should store environment lock files and stimulus/model
artifacts separately when exact reproducibility is required.

## Safe scalar identifiers

Schema 1 and schema 2 never derive an HDF5 path from a stimulus ID. Image
database entries are stored under ordered numeric groups and each ID is encoded
separately with an explicit scalar type. Supported IDs are `bool`, `int`,
finite `float`, and UTF-8 `str`; this preserves distinctions such as `1` versus
`"1"` and safely handles slashes and arbitrary Unicode text. Non-finite float
IDs (`NaN` and infinities) and unsupported ID values fail the save before the
destination is replaced. The same typed scalar encoding is used for
`trial_stim_ids`, object stimulus labels, and visual-representation IDs;
missing object labels may use `None`, `pandas.NA`, or `pandas.NaT`, but
arbitrary objects are rejected rather than converted to empty strings.

## Trial metadata

Trial metadata (`trial_meta`) uses `encoding="pandas_v1"` to store column
labels, the columns index type and name, row index values and names, and dtype
metadata separately from values. It round-trips:

- NumPy numeric, boolean, and string dtypes (including `NaN` values);
- zero-column `DataFrame` instances (preserving the row and column index);
- pandas nullable integer/float/boolean/string dtypes;
- categoricals (including ordering and naive or timezone-aware datetime
  categories);
- standalone naive or timezone-aware datetime columns.

Object columns are accepted only when every value is one of the supported
scalar or missing types (non-finite floats such as `NaN` are permitted in
`trial_meta` scalar sequences). Unsupported extension dtypes or arbitrary Python
objects fail clearly instead of being stringified.

## Atomic writes

Saves are written to a temporary file in the destination directory, flushed,
closed, reopened for basic header/layout validation, and installed with
`os.replace`. Any encoding, write, validation, or replacement failure leaves an
existing destination unchanged and removes the temporary file. Overwriting
preserves the destination's permission bits; newly created files receive the
normal process-umask-respecting mode. Lazy neuro, image, and activation readers
capture the backing file identity and fail explicitly if the pathname is later
atomically replaced, preventing data from different snapshots from being mixed.
When `BaseData.save()` atomically replaces the exact file backing an attached
`LazyH5Dict`, the dictionary's cached file identity is refreshed in place (and
its key index cleared) so subsequent lazy reads continue against the new
snapshot.
