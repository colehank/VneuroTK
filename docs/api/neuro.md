# Neuro

Neural-domain primitives for VneuroTK.

## NeuroData

```{eval-rst}
.. autoclass:: vneurotk.neuro.base.NeuroData
   :members:
```
## TrialStructure

`TrialStructure` stores per-trial intervals (`trial_starts`, `trial_ends`,
`vision_onsets`) and `trial_stim_ids`, supporting overlapping continuous trials
without requiring dense sample-level label or trial-ID arrays.

```{eval-rst}
.. autoclass:: vneurotk.neuro.trial.TrialStructure
   :members:
```
## Builders

```{eval-rst}
.. autofunction:: vneurotk.neuro.trial.build_trial_structure_epochs
```
```{eval-rst}
.. autofunction:: vneurotk.neuro.trial.build_trial_structure_continuous
```

## MNE utility

```{eval-rst}
.. autofunction:: vneurotk.utils.mne_utils.get_event_samples
```
