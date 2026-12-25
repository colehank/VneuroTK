# Core

Joint data object and shared primitives.

## BaseData

`BaseData` unifies neural data, stimulus/trial structure, metadata, and
optional visual representations across `"continuous"`, `"epochs"`, and
`"patterns"` modes. Common workflows include constructing recordings directly
from MNE objects via `BaseData.from_mne`, configuring stimulus timing with
`configure(..., unit="auto" | "seconds" | "samples", allow_overlap=True)`,
subsetting with `select_trials` and `pick_channels`, and transforming layouts
with `to_epochs`, `to_patterns`, and `average_by_stimulus`.

```{eval-rst}
.. autoclass:: vneurotk.core.recording.BaseData
   :members:
```
## Data modes

```{eval-rst}
.. autodata:: vneurotk.core.recording.DataMode
```

## Metadata dictionaries

`NeuroInfo`, `VisionInfo`, and `TrialInfo` are `TypedDict` boundary types for the known metadata keys. Runtime values remain ordinary mutable dictionaries, so existing dict inputs, extra keys, persistence, and equality behavior remain compatible.

```{eval-rst}
.. autoclass:: vneurotk.core.metadata.NeuroInfo
   :members:
```
```{eval-rst}
.. autoclass:: vneurotk.core.metadata.VisionInfo
   :members:
```
```{eval-rst}
.. autoclass:: vneurotk.core.metadata.TrialInfo
   :members:
```
## StimulusSet

```{eval-rst}
.. autoclass:: vneurotk.core.stimulus.StimulusSet
   :members:
```
## Info

```{eval-rst}
.. autoclass:: vneurotk.core.info.Info
   :members:
```