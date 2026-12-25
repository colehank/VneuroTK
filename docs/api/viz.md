# Visualization

Matplotlib plots for inspecting stimulus timing and neural activity. This API is separate from [`vneurotk.vision`](vision.md), which extracts DNN representations from images. Install plotting support with `vneurotk[viz]`; see the [visualization guide](../usage/viz) for runnable examples.

## Supported data and units

`BaseData.plot` supports `continuous` recordings and pre-epoched `epochs`; epochs are flattened across trial and time for display. It rejects `patterns` because aggregated pattern rows have no time axis. Neural data and a positive, finite `neuro_info["sfreq"]` must be available. Configured trial metadata is optional: an unconfigured time-series can still show neural activity, while configured stimulus labels, trial IDs, and trial windows add the trial-setting panel.

For both public entry points, pass `unit="auto" | "seconds" | "samples"` to control how display-window and trial-window bounds are interpreted. Under the default `unit="auto"`:

- integral bounds, including NumPy integer scalars, are sample indices;
- non-integral real bounds, including values such as `2.0`, are seconds and are converted with `sfreq`;
- the two finite bounds must be ordered and overlap the recording.

This makes `2` sample 2, but `2.0` two seconds under `unit="auto"`. Use `unit="seconds"` or `unit="samples"` to enforce explicit units regardless of numeric type.

## `BaseData.plot`

The convenience method uses the recording's neural data, sampling frequency, and configured trial intervals (supporting overlapping continuous trials). It returns a caller-owned Matplotlib `Figure` for annotation, saving, or closing. Plotting requires Matplotlib from the `viz` extra.

```{eval-rst}
.. automethod:: vneurotk.core.recording.BaseData.plot
   :no-index:
```

## `plot_data`

Use the lower-level function for arrays that are not wrapped in `BaseData`. `neuro` must be a nonempty two-dimensional array shaped `(n_samples, n_channels)` and `sfreq` must be positive and finite.

Trial timing can be supplied either in legacy sample-level form (`visual` with optional `trial` and `trial_window`) or in compact interval form (`trial_starts`, `trial_ends`, `vision_onsets`, and `trial_stim_ids` passed together, in which case `visual` may be `None`). Interval mode supports overlapping continuous trials directly. In sample-level mode, null visual values represent no stimulus, `trial` and `trial_window` must be supplied together, and `trial_window` may be one shared ordered pair or one pair per referenced trial ID. Trial windows must span at least one sample.

```{eval-rst}
.. autofunction:: vneurotk.viz.data.plot_data
```

See the [visualization example](../example_ipynb/viz) for a complete synthetic evoked-response workflow and the [DNN vision API](vision.md) when the goal is image feature extraction rather than plotting.
