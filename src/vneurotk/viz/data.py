"""Visualization utilities for neural recordings."""

from __future__ import annotations

from collections.abc import Sequence
from math import floor
from numbers import Integral, Real
from typing import Literal, TypeAlias, cast

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger

from .utils import _is_null, _smart_ticks, _truncate_label

PlotNumber: TypeAlias = int | float | np.integer | np.floating
PlotWindow: TypeAlias = Sequence[PlotNumber]
WindowUnit: TypeAlias = Literal["auto", "seconds", "samples"]

_VALID_UNITS = ("auto", "seconds", "samples")


def plot_data(
    neuro: np.ndarray,
    visual: np.ndarray | None,
    sfreq: float,
    trial: np.ndarray | None = None,
    trial_window: PlotWindow | Sequence[PlotWindow] | None = None,
    figsize: tuple[float, float] = (6, 3),
    window: tuple[float | int, float | int] = (0.0, 5.0),
    cmap_neuro: str = "Greys",
    cmap_ontime: str = "summer",
    color_offtime: str = "black",
    marker_size: float = 40,
    *,
    unit: Literal["auto", "seconds", "samples"] = "auto",
    trial_starts: np.ndarray | None = None,
    trial_ends: np.ndarray | None = None,
    vision_onsets: np.ndarray | None = None,
    trial_stim_ids: np.ndarray | None = None,
) -> plt.Figure:
    """Plot neural activity alongside stimulus labels.

    Parameters
    ----------
    neuro : np.ndarray
        Neural data, shape ``(n_samples, n_channels)``.
    visual : np.ndarray or None
        Label vector, shape ``(n_samples,)``.  May be ``None`` when
        unconfigured or when compact trial intervals are supplied.
    sfreq : float
        Sampling frequency in Hz.
    trial : np.ndarray or None
        Trial-ID vector, shape ``(n_samples,)``.  When provided together
        with *trial_window*, every in-trial timepoint is scatter-plotted
        and coloured by its position inside the trial window.
    trial_window : list of real, list of two-value lists, or None
        A single ``[start, end]`` relative to stimulus onset, or one such
        window per trial ID.  Per-trial windows support epochs whose stimulus
        onset differs between trials.  When ``unit="auto"``, real non-integral
        values are interpreted as **seconds** and integral values as **samples**
        (the same numeric convention used by
        :meth:`~vneurotk.core.recording.BaseData.configure`).
    figsize : tuple of float
        Figure size ``(width, height)`` in inches.
    window : tuple of float | int
        Display window ``(start, end)``.  Interpreted according to *unit*.
    cmap_neuro : str
        Colormap for the neural activity heatmap.
    cmap_ontime : str
        Colormap for in-trial time of stimulus labels.
    color_offtime : str
        Color for in-trial pre-onset baseline points (``t < 0``).
    marker_size : float
        Marker size for scatter points.
    unit : {"auto", "seconds", "samples"}
        Unit convention for *window* and *trial_window*:

        - ``"auto"``: integral values are samples, non-integral reals are seconds.
        - ``"seconds"``: all bounds are interpreted as seconds.
        - ``"samples"``: all bounds must be integral sample counts.
    trial_starts : np.ndarray or None
        Optional 1-D array of trial start sample indices (inclusive).
        Must be provided together with *trial_ends*, *vision_onsets*, and
        *trial_stim_ids*.
    trial_ends : np.ndarray or None
        Optional 1-D array of trial end sample indices (exclusive).
    vision_onsets : np.ndarray or None
        Optional 1-D array of stimulus onset sample indices per trial.
    trial_stim_ids : np.ndarray or None
        Optional 1-D array of stimulus labels per trial.

    Returns
    -------
    matplotlib.figure.Figure
        The generated figure.
    """
    neuro, visual, sfreq, trial, window, intervals = _validate_plot_inputs(
        neuro,
        visual,
        sfreq,
        trial,
        trial_window,
        window,
        unit=unit,
        trial_starts=trial_starts,
        trial_ends=trial_ends,
        vision_onsets=vision_onsets,
        trial_stim_ids=trial_stim_ids,
    )

    # -- Convert window to samples --
    raw_start = _plot_bound_to_sample(window[0], sfreq, unit=unit)
    raw_end = _plot_bound_to_sample(window[1], sfreq, unit=unit)
    if raw_start >= raw_end:
        raise ValueError("window must place its start before end.")
    s_start = max(raw_start, 0)
    s_end = min(raw_end, neuro.shape[0])
    if s_start >= s_end:
        raise ValueError("window does not contain any samples from the recording.")
    if unit == "seconds" or (unit == "auto" and isinstance(window[0], Real) and not isinstance(window[0], Integral)):
        logger.info("plot window: {}-{} s (samples {}-{}).", window[0], window[1], s_start, s_end)
    else:
        logger.info("plot window: {}-{} samples.", s_start, s_end)

    X_win = neuro[s_start:s_end]
    n_win = s_end - s_start
    times = np.arange(s_start, s_end) / sfreq
    t_min, t_max = float(times[0]), float(times[-1])

    # -- Parse labels --
    if intervals is not None:
        t_starts, t_ends, v_onsets, t_stim_ids = intervals
        in_sample_times, in_y_cat, in_rel_time, tick_labels = _parse_labels_from_intervals(
            s_start,
            s_end,
            sfreq,
            t_starts,
            t_ends,
            v_onsets,
            t_stim_ids,
        )
    elif trial is not None and trial_window is not None:
        tw_samples = _trial_windows_to_samples(trial_window, sfreq, unit=unit)
        # Build stim_map from FULL arrays using vectorized valid-index filtering
        if visual is not None:
            full_stim_map = _build_full_stim_map(visual, trial)
            y_win = visual[s_start:s_end]
        else:
            full_stim_map = {}
            y_win = np.full(n_win, None, dtype=object)

        trial_win = trial[s_start:s_end]
        is_stim, y_cat, intrial_time, tick_labels = _parse_labels_with_trial(
            y_win,
            trial_win,
            tw_samples,
            sfreq,
            full_stim_map,
            full_trial=trial,
            s_start=s_start,
        )
        in_sample_times = times[is_stim]
        in_y_cat = y_cat[is_stim]
        in_rel_time = intrial_time[is_stim]
    elif visual is not None:
        y_win = visual[s_start:s_end]
        is_stim, y_cat, intrial_time, tick_labels = _parse_labels(y_win)
        intrial_time = intrial_time / sfreq  # samples -> seconds
        in_sample_times = times[is_stim]
        in_y_cat = y_cat[is_stim]
        in_rel_time = intrial_time[is_stim]
    else:
        in_sample_times = np.empty(0, dtype=float)
        in_y_cat = np.empty(0, dtype=int)
        in_rel_time = np.empty(0, dtype=float)
        tick_labels = ["none"]

    # -- Layout --
    fig = plt.figure(figsize=figsize, constrained_layout=True)
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1, 0.015],
        height_ratios=[0.8, 1],
        hspace=0.12,
        wspace=0.02,
    )
    ax_y = fig.add_subplot(gs[0, 0])
    cax_y = fig.add_subplot(gs[0, 1])
    ax_x = fig.add_subplot(gs[1, 0], sharex=ax_y)
    cax_x = fig.add_subplot(gs[1, 1])

    # -- Upper panel: stimulus labels --
    ax_y.set_title("Trial setting", fontsize=10, loc="left")

    # In-trial points with combined baseline (< 0) + active (>= 0) colormap
    if len(in_rel_time) > 0:
        vmin = float(np.nanmin(in_rel_time))
        vmax = float(np.nanmax(in_rel_time))
        combined_cmap, trial_norm = _build_trial_cmap_and_norm(
            vmin,
            vmax,
            cmap_ontime,
            color_offtime,
        )
        sc = ax_y.scatter(
            in_sample_times,
            in_y_cat,
            c=in_rel_time,
            cmap=combined_cmap,
            norm=trial_norm,
            s=marker_size,
            marker=".",
            rasterized=True,
            linewidths=0,
        )
        cbar_y = fig.colorbar(sc, cax=cax_y)
        cbar_y.set_label("In-trial Time (s)", fontsize=10)
        _apply_ticks(cbar_y, vmin, vmax, is_cbar=True)
    else:
        cax_y.axis("off")

    ax_y.set_yticks(range(len(tick_labels)))
    ax_y.set_yticklabels(tick_labels, fontsize=8)
    ax_y.set_ylim(-0.5, len(tick_labels) - 0.5)
    ax_y.set_ylabel("Label", fontsize=10)
    ax_y.grid(True, alpha=0.3, axis="y")
    ax_y.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

    # -- Lower panel: neural activity --
    ax_x.set_title("Neural Activity", fontsize=10, loc="left")
    if t_min == t_max:
        half_sample = 0.5 / sfreq
        imshow_extent = (t_min - half_sample, t_max + half_sample, 0.0, float(X_win.shape[1]))
    else:
        imshow_extent = (t_min, t_max, 0.0, float(X_win.shape[1]))
    im = ax_x.imshow(
        X_win.T,
        aspect="auto",
        origin="lower",
        extent=imshow_extent,
        cmap=cmap_neuro,
        interpolation="nearest",
    )
    cbar_x = fig.colorbar(im, cax=cax_x)
    cbar_x.set_label("Amplitude", fontsize=10)

    _apply_ticks(cbar_x, float(np.min(X_win)), float(np.max(X_win)), is_cbar=True)
    _apply_ticks(ax_x, t_min, t_max, axis="x")
    _apply_ticks(ax_x, 0, X_win.shape[1], axis="y", force_int=True)

    ax_x.set_xlabel("In-sample Time (s)", fontsize=10)
    ax_x.set_ylabel("Channel", fontsize=10)

    # -- Cleanup --
    for ax in (ax_y, ax_x):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax_y.spines["bottom"].set_visible(False)
    fig.align_ylabels([ax_y, ax_x])

    return fig


def _is_null_array(arr: np.ndarray) -> np.ndarray:
    """Return a boolean mask marking null elements in a 1-D array."""
    kind = arr.dtype.kind
    if kind in ("i", "u", "b"):
        return np.zeros(arr.shape, dtype=bool)
    if kind in ("f", "c"):
        return np.isnan(arr)
    if kind in ("M", "m"):
        return np.isnat(arr)
    if kind == "U":
        return arr == ""
    return np.fromiter((_is_null(v) for v in arr), dtype=bool, count=len(arr))


def _build_full_stim_map(visual: np.ndarray, trial: np.ndarray) -> dict[int, str]:
    """Build ``{trial_id: stim_label}`` using vectorized null filtering."""
    trial_valid_idx = np.flatnonzero(~_is_null_array(trial))
    if len(trial_valid_idx) == 0:
        return {}
    vis_at_trial = visual[trial_valid_idx]
    onset_idx = trial_valid_idx[~_is_null_array(vis_at_trial)]
    if len(onset_idx) == 0:
        return {}
    return {int(t): str(v) for t, v in zip(trial[onset_idx], visual[onset_idx], strict=True)}


def _validate_interval_numeric(name: str, arr: np.ndarray) -> np.ndarray:
    """Validate and cast a 1-D sample-index interval array to ``int64``."""
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}.")
    if arr.dtype.kind in ("i", "u"):
        return arr.astype(np.int64, copy=False)
    if arr.dtype.kind == "f":
        if not np.all(np.isfinite(arr)) or not np.all(np.floor(arr) == arr):
            raise ValueError(f"{name} must contain finite integer sample indices.")
        return arr.astype(np.int64)
    raise ValueError(f"{name} must contain finite integer sample indices.")


def _validate_plot_inputs(
    neuro: np.ndarray,
    visual: np.ndarray | None,
    sfreq: float,
    trial: np.ndarray | None,
    trial_window: PlotWindow | Sequence[PlotWindow] | None,
    window: tuple[float | int, float | int],
    *,
    unit: WindowUnit = "auto",
    trial_starts: np.ndarray | None = None,
    trial_ends: np.ndarray | None = None,
    vision_onsets: np.ndarray | None = None,
    trial_stim_ids: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    float,
    np.ndarray | None,
    tuple[float | int, float | int],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
]:
    """Validate and normalize the public plotting inputs."""
    if unit not in _VALID_UNITS:
        raise ValueError(f"unit must be one of {_VALID_UNITS}, got {unit!r}.")

    neuro = np.asarray(neuro)
    if neuro.ndim != 2:
        raise ValueError(f"neuro must be a nonempty two-dimensional array, got shape {neuro.shape}.")
    if neuro.shape[0] == 0 or neuro.shape[1] == 0:
        raise ValueError(f"neuro must be a nonempty two-dimensional array, got shape {neuro.shape}.")

    if visual is not None:
        visual = np.asarray(visual)
        if visual.ndim != 1 or len(visual) != neuro.shape[0]:
            raise ValueError("visual must be one-dimensional with the same number of samples as neuro.")

    if isinstance(sfreq, (bool, np.bool_)) or not isinstance(sfreq, Real) or not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError("sfreq must be positive and finite.")
    sfreq_f = float(sfreq)

    if len(window) != 2 or any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) for value in window
    ):
        raise ValueError("window must contain exactly two finite real bounds.")

    interval_args = (trial_starts, trial_ends, vision_onsets, trial_stim_ids)
    intervals: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    if any(arg is not None for arg in interval_args):
        if not all(arg is not None for arg in interval_args):
            raise ValueError(
                "trial_starts, trial_ends, vision_onsets, and trial_stim_ids must all be provided together."
            )
        t_starts = _validate_interval_numeric("trial_starts", np.asarray(trial_starts))
        t_ends = _validate_interval_numeric("trial_ends", np.asarray(trial_ends))
        v_onsets = _validate_interval_numeric("vision_onsets", np.asarray(vision_onsets))
        t_stim_ids = np.asarray(trial_stim_ids)
        if t_stim_ids.ndim != 1:
            raise ValueError(f"trial_stim_ids must be one-dimensional, got shape {t_stim_ids.shape}.")
        n_trials = len(t_starts)
        if len(t_ends) != n_trials or len(v_onsets) != n_trials or len(t_stim_ids) != n_trials:
            raise ValueError("trial_starts, trial_ends, vision_onsets, and trial_stim_ids must have the same length.")
        if np.any(t_ends < t_starts):
            raise ValueError("trial_ends must be greater than or equal to trial_starts.")
        intervals = (t_starts, t_ends, v_onsets, t_stim_ids)

    if intervals is None and (trial is None) != (trial_window is None):
        raise ValueError("trial and trial_window must be provided together.")
    if trial is not None:
        trial = np.asarray(trial)
        if trial.ndim != 1 or len(trial) != neuro.shape[0]:
            raise ValueError("trial must be one-dimensional with the same number of samples as neuro.")
        if intervals is None:
            _validate_trial_windows(
                trial,
                cast(PlotWindow | Sequence[PlotWindow], trial_window),
                sfreq_f,
                unit=unit,
            )

    return neuro, visual, sfreq_f, trial, window, intervals


def _validate_trial_windows(
    trial: np.ndarray,
    trial_window: PlotWindow | Sequence[PlotWindow],
    sfreq: float,
    *,
    unit: WindowUnit = "auto",
) -> None:
    """Validate trial identifiers and their shared or per-trial windows."""
    kind = trial.dtype.kind
    trial_ids: set[int]
    if kind in ("i", "u"):
        if trial.size > 0 and np.any(trial < 0):
            raise ValueError("trial IDs must be null or nonnegative integers.")
        trial_ids = {int(v) for v in np.unique(trial)} if trial.size > 0 else set()
    elif kind == "f":
        valid = trial[~np.isnan(trial)]
        if valid.size > 0:
            if not np.all(np.isfinite(valid)) or np.any(valid < 0) or np.any(np.floor(valid) != valid):
                raise ValueError("trial IDs must be null or nonnegative integers.")
            trial_ids = {int(v) for v in np.unique(valid.astype(np.int64))}
        else:
            trial_ids = set()
    elif kind == "b":
        raise ValueError("trial IDs must be null or nonnegative integers.")
    else:
        trial_ids = set()
        for value in trial:
            if _is_null(value):
                continue
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError("trial IDs must be null or nonnegative integers.")
            trial_id = int(value)
            if trial_id != value or trial_id < 0:
                raise ValueError("trial IDs must be null or nonnegative integers.")
            trial_ids.add(trial_id)

    converted = _trial_windows_to_samples(trial_window, sfreq, unit=unit)
    shared = len(converted) == 2 and all(isinstance(value, Integral) for value in converted)
    windows = [cast(list[int], converted)] if shared else cast(list[list[int]], converted)
    if not shared and trial_ids and max(trial_ids) >= len(windows):
        raise ValueError("trial_window must provide a window for every referenced trial ID.")
    selected = windows if shared else [windows[trial_id] for trial_id in trial_ids]
    if any(len(bounds) != 2 or bounds[0] >= bounds[1] for bounds in selected):
        raise ValueError("each trial window must contain two ordered bounds spanning at least one sample.")


def _plot_bound_to_sample(value: PlotNumber, sfreq: float, *, unit: WindowUnit = "auto") -> int:
    """Convert one plotting bound to a sample count using *unit*."""
    if unit == "seconds":
        return int(round(float(value) * sfreq))
    if unit == "samples":
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
            raise ValueError(f"Bound must be an integer when unit='samples', got {value!r}.")
        return int(value)
    if isinstance(value, Integral):
        return int(value)
    return int(round(float(value) * sfreq))


def _trial_windows_to_samples(
    trial_window: PlotWindow | Sequence[PlotWindow],
    sfreq: float,
    *,
    unit: WindowUnit = "auto",
) -> list[int] | list[list[int]]:
    """Convert a shared or per-trial plotting window to sample offsets."""
    if len(trial_window) == 2 and all(
        isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) for value in trial_window
    ):
        shared = cast(PlotWindow, trial_window)
        return [_plot_bound_to_sample(value, sfreq, unit=unit) for value in shared]
    per_trial = cast(Sequence[PlotWindow], trial_window)
    return [[_plot_bound_to_sample(value, sfreq, unit=unit) for value in window] for window in per_trial]


class _TrialBoundaryNorm(mcolors.Normalize):
    """Normalize in-trial times so ``t < 0`` stays strictly below *split* and ``t >= 0`` at/above *split*."""

    def __init__(self, vmin: float, vmax: float, split: float) -> None:
        super().__init__(vmin=vmin, vmax=vmax)
        self._split = float(split)

    def __call__(self, value, clip=None):
        result, is_scalar = self.process_value(value)
        self.autoscale_None(result)
        vmin = float(self.vmin) if self.vmin is not None else 0.0
        vmax = float(self.vmax) if self.vmax is not None else 0.0
        if vmin >= 0 or vmax < 0 or vmin == vmax:
            return super().__call__(value, clip=clip)

        vals = np.ma.asarray(result, dtype=float)
        out = np.ma.empty_like(vals, dtype=float)
        neg = vals < 0
        pos = ~neg
        low_max = float(np.nextafter(self._split, 0.0))
        high_min = float(np.nextafter(self._split, 1.0))

        if np.ma.any(neg):
            out[neg] = np.clip((vals[neg] - vmin) / (-vmin) * low_max, 0.0, low_max)
        if np.ma.any(pos):
            if vmax > 0:
                out[pos] = np.clip(high_min + (vals[pos] / vmax) * (1.0 - high_min), high_min, 1.0)
            else:
                out[pos] = 1.0

        if is_scalar:
            return float(out)
        return out

    def inverse(self, value):
        vmin = float(self.vmin) if self.vmin is not None else 0.0
        vmax = float(self.vmax) if self.vmax is not None else 0.0
        if vmin >= 0 or vmax < 0 or vmin == vmax:
            return super().inverse(value)

        vals = np.asarray(value, dtype=float)
        out = np.empty_like(vals, dtype=float)
        neg = vals < self._split
        out[neg] = vmin + (vals[neg] / self._split) * (-vmin)
        if vmax > 0:
            out[~neg] = ((vals[~neg] - self._split) / (1.0 - self._split)) * vmax
        else:
            out[~neg] = 0.0
        return float(out) if np.ndim(value) == 0 else out


def _build_trial_cmap_and_norm(
    vmin: float,
    vmax: float,
    active_cmap: str,
    baseline_color: str,
    n_colors: int = 1024,
) -> tuple[mcolors.Colormap, mcolors.Normalize]:
    """Build a colormap and boundary-exact normalization for in-trial times.

    Guarantees that every ``t < 0`` maps to *baseline_color* and every
    ``t >= 0`` (including exact onset ``t == 0.0``) maps to *active_cmap*
    regardless of bin rounding or ``vmin``/``vmax`` ratio.
    """
    if vmin >= 0:
        norm_vmax = vmax if vmax > vmin else vmin + 1.0
        return plt.get_cmap(active_cmap), mcolors.Normalize(vmin=vmin, vmax=norm_vmax)
    base_rgba = mcolors.to_rgba(baseline_color)
    if vmax < 0:
        norm_vmax = vmax if vmax > vmin else vmin + 1.0
        return mcolors.ListedColormap([base_rgba]), mcolors.Normalize(vmin=vmin, vmax=norm_vmax)

    act_cmap = plt.get_cmap(active_cmap)
    if vmax == 0:
        n_baseline = n_colors - 1
        colors = [base_rgba] * n_baseline + [act_cmap(0.0)]
        return mcolors.ListedColormap(colors), _TrialBoundaryNorm(vmin, 0.0, n_baseline / n_colors)

    span = vmax - vmin
    n_baseline = max(1, min(n_colors - 1, int(floor(abs(vmin) / span * n_colors))))
    n_active = n_colors - n_baseline
    colors = [base_rgba] * n_baseline + [act_cmap(i / max(n_active - 1, 1)) for i in range(n_active)]
    return mcolors.ListedColormap(colors), _TrialBoundaryNorm(vmin, vmax, n_baseline / n_colors)


def _build_trial_cmap(
    vmin: float,
    vmax: float,
    active_cmap: str,
    baseline_color: str,
    n_colors: int = 256,
) -> mcolors.Colormap:
    """Build a colormap that is constant *baseline_color* for values < 0
    and the given *active_cmap* for values >= 0.

    If *vmin* >= 0 (no baseline), the original *active_cmap* is returned.
    If *vmax* < 0 (baseline only), a solid *baseline_color* colormap is returned.
    """
    cmap, _ = _build_trial_cmap_and_norm(vmin, vmax, active_cmap, baseline_color, n_colors=n_colors)
    return cmap


def _apply_ticks(
    target,
    vmin: float,
    vmax: float,
    *,
    is_cbar: bool = False,
    axis: str = "x",
    force_int: bool = False,
):
    """Apply smart ticks to an Axes or colorbar.

    Parameters
    ----------
    target : matplotlib Axes or colorbar
        The object to format.
    vmin, vmax : float
        Data range.
    is_cbar : bool
        True when *target* is a colorbar.
    axis : ``'x'`` or ``'y'``
        Which axis to format (ignored for colorbars).
    force_int : bool
        Round tick values to integers.
    """
    if np.isnan(vmin) or np.isnan(vmax) or vmin == vmax:
        return

    ticks, fmt, offset_str = _smart_ticks(vmin, vmax, force_int=force_int)

    if is_cbar:
        target.set_ticks(ticks)
        target.ax.yaxis.set_major_formatter(fmt)
        target.ax.tick_params(labelsize=8)
        if offset_str:
            target.ax.set_title(offset_str, fontsize=8, pad=4, loc="left")
    elif axis == "y":
        target.set_yticks(ticks)
        target.set_ylim(vmin, vmax)
        target.yaxis.set_major_formatter(fmt)
        target.tick_params(axis="y", labelsize=8)
    else:
        target.set_xticks(ticks)
        target.set_xlim(vmin, vmax)
        target.xaxis.set_major_formatter(fmt)
        target.tick_params(axis="x", labelsize=8)


def _parse_labels_from_intervals(
    s_start: int,
    s_end: int,
    sfreq: float,
    trial_starts: np.ndarray,
    trial_ends: np.ndarray,
    vision_onsets: np.ndarray,
    trial_stim_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Parse trial annotations directly from compact trial interval arrays.

    Filters only trials overlapping ``[s_start, s_end)`` in ``O(n_trials)``
    vectorized time and supports overlapping trials, post-onset windows, and
    trials clipped on both sides of the display window.

    Returns
    -------
    in_sample_times : np.ndarray
        Absolute times in seconds for every visible in-trial point.
    in_y_cat : np.ndarray
        Category index per visible in-trial point (``0`` for baseline/null).
    in_rel_time : np.ndarray
        In-trial time in seconds relative to each trial's stimulus onset.
    tick_labels : list of str
        Tick labels ``["none", stim_0, stim_1, ...]``.
    """
    overlap_idx = np.flatnonzero((trial_ends > s_start) & (trial_starts < s_end))

    if len(overlap_idx) == 0:
        return (
            np.empty(0, dtype=float),
            np.empty(0, dtype=int),
            np.empty(0, dtype=float),
            ["none"],
        )

    unique_stims: list[str] = []
    cat_map: dict[str, int] = {}
    sample_chunks: list[np.ndarray] = []
    cat_chunks: list[np.ndarray] = []
    rel_chunks: list[np.ndarray] = []

    for idx in overlap_idx:
        a = max(int(trial_starts[idx]), s_start)
        b = min(int(trial_ends[idx]), s_end)
        if b <= a:
            continue
        sample_indices = np.arange(a, b, dtype=np.int64)
        rel_time = (sample_indices - int(vision_onsets[idx])) / sfreq
        sid = trial_stim_ids[idx]
        if _is_null(sid):
            cat_id = 0
        else:
            sid_str = str(sid)
            cat_id = cat_map.get(sid_str, 0)
            if cat_id == 0:
                cat_id = len(unique_stims) + 1
                cat_map[sid_str] = cat_id
                unique_stims.append(sid_str)
        cats = np.where(rel_time < 0, 0, cat_id).astype(int, copy=False)
        sample_chunks.append(sample_indices)
        cat_chunks.append(cats)
        rel_chunks.append(rel_time)

    if not sample_chunks:
        return (
            np.empty(0, dtype=float),
            np.empty(0, dtype=int),
            np.empty(0, dtype=float),
            ["none"],
        )

    in_sample_times = np.concatenate(sample_chunks) / sfreq
    in_y_cat = np.concatenate(cat_chunks)
    in_rel_time = np.concatenate(rel_chunks)
    tick_labels = ["none"] + [_truncate_label(s) for s in unique_stims]
    return in_sample_times, in_y_cat, in_rel_time, tick_labels


def _find_trial_first_pos(full_trial: np.ndarray, s_start: int, tid: int, fallback_pos: int) -> int:
    """Find the start sample index of a contiguous trial *tid* in *full_trial*."""
    if s_start <= 0:
        return fallback_pos
    kind = full_trial.dtype.kind
    if kind in ("i", "u", "f"):
        end = s_start
        chunk = 4096
        while end > 0:
            start = max(0, end - chunk)
            seg = full_trial[start:end]
            matches = seg == tid
            if np.all(matches):
                end = start
                chunk *= 2
                continue
            mismatch_idx = np.flatnonzero(~matches)
            return start + int(mismatch_idx[-1]) + 1
        return 0
    pos = s_start
    while pos > 0 and not _is_null(full_trial[pos - 1]) and int(full_trial[pos - 1]) == tid:
        pos -= 1
    return pos


def _parse_labels(y_win: np.ndarray):
    """Parse a label vector into categorical indices and in-trial times.

    Parameters
    ----------
    y_win : np.ndarray
        Label vector, length *n*.

    Returns
    -------
    is_stim : np.ndarray
        Boolean mask where True = stimulus present.
    y_cat : np.ndarray
        Integer category index per sample (0 = none).
    intrial_time : np.ndarray
        Samples since trial onset; NaN outside trials.
    tick_labels : list of str
        Tick labels ``["none", stim_0, stim_1, ...]``.
    """
    n = len(y_win)

    is_none = _is_null_array(y_win)
    is_stim = ~is_none
    y_clean = np.full(n, None, dtype=object)
    if np.any(is_stim):
        stim_idx = np.flatnonzero(is_stim)
        if y_win.dtype.kind == "U":
            y_clean[stim_idx] = y_win[stim_idx]
        else:
            y_clean[stim_idx] = np.fromiter(
                (str(v) for v in y_win[stim_idx]),
                dtype=object,
                count=len(stim_idx),
            )

    # In-trial time: samples since each trial onset
    intrial_time = np.full(n, np.nan)
    if np.any(is_stim):
        changed = np.concatenate(([True], y_clean[1:] != y_clean[:-1]))
        starts = np.where(is_stim & changed)[0]
        for s in starts:
            e = s + 1
            while e < n and y_clean[e] == y_clean[s]:
                e += 1
            intrial_time[s:e] = np.arange(e - s, dtype=float)

    # Categorical mapping
    unique_stims = list(dict.fromkeys(y_clean[is_stim]))
    cat_map: dict[object, int] = {None: 0, **{stim: i + 1 for i, stim in enumerate(unique_stims)}}
    y_cat = np.zeros(n, dtype=int)
    if np.any(is_stim):
        stim_idx = np.flatnonzero(is_stim)
        y_cat[stim_idx] = np.fromiter(
            (cat_map[v] for v in y_clean[stim_idx]),
            dtype=int,
            count=len(stim_idx),
        )
    tick_labels = ["none"] + [_truncate_label(s) for s in unique_stims]

    return is_stim, y_cat, intrial_time, tick_labels


def _parse_labels_with_trial(
    y_win: np.ndarray,
    trial_win: np.ndarray,
    trial_windows: list[int] | list[list[int]],
    sfreq: float,
    stim_map: dict[int, str] | None = None,
    *,
    full_trial: np.ndarray | None = None,
    s_start: int = 0,
):
    """Parse labels using the trial array so every in-trial point is coloured.

    Parameters
    ----------
    y_win : np.ndarray
        Sliced visual array (length *n*).
    trial_win : np.ndarray
        Sliced trial array (length *n*).  Non-null values give the trial ID.
    trial_windows : list of int or list of two-int lists
        Shared ``[start, end]`` in samples relative to onset, or one window
        per trial ID.
    sfreq : float
        Sampling frequency.
    stim_map : dict or None
        Pre-built mapping ``{trial_id: stim_label}``.  When *None* the
        mapping is derived from *y_win* (may miss trials whose onset is
        outside the window).
    full_trial : np.ndarray or None
        Full trial vector used to resolve exact start positions for trials
        clipped at the display-window boundaries.
    s_start : int
        Start sample index of *trial_win* within *full_trial*.

    Returns
    -------
    is_in_trial, y_cat, intrial_time, tick_labels
        Same semantics as :func:`_parse_labels` but *is_in_trial* marks
        **every** in-trial timepoint (not just onsets).
    """
    n = len(y_win)
    shared_window = len(trial_windows) == 2 and all(isinstance(value, Integral) for value in trial_windows)
    shared_trial_window = cast(list[int], trial_windows) if shared_window else None
    per_trial_windows = cast(list[list[int]], trial_windows) if not shared_window else None

    # --- identify in-trial timepoints ---
    is_in_trial = ~_is_null_array(trial_win)
    tids_int = np.full(n, -1, dtype=np.int64)
    if np.any(is_in_trial):
        if trial_win.dtype.kind in ("i", "u"):
            tids_int[is_in_trial] = trial_win[is_in_trial].astype(np.int64, copy=False)
        elif trial_win.dtype.kind == "f":
            tids_int[is_in_trial] = trial_win[is_in_trial].astype(np.int64)
        else:
            tids_int[is_in_trial] = np.fromiter(
                (int(v) for v in trial_win[is_in_trial]),
                dtype=np.int64,
                count=int(np.count_nonzero(is_in_trial)),
            )

    # --- map trial_id -> stim label ---
    if stim_map is None:
        valid_onset = is_in_trial & ~_is_null_array(y_win)
        onset_idx = np.flatnonzero(valid_onset)
        stim_map = {int(tids_int[i]): str(y_win[i]) for i in onset_idx}

    # --- categorical mapping (only stims visible in the window) ---
    unique_tids = [int(t) for t in np.unique(tids_int[is_in_trial])] if np.any(is_in_trial) else []
    window_stims = dict.fromkeys(stim_map[tid] for tid in unique_tids if tid in stim_map)
    unique_stims = list(window_stims)
    cat_map: dict[str | None, int] = {None: 0}
    cat_map.update({s: i + 1 for i, s in enumerate(unique_stims)})

    y_cat = np.zeros(n, dtype=int)
    intrial_time = np.full(n, np.nan)

    # --- assign y-category and intrial_time for every in-trial point ---
    for tid in unique_tids:
        indices = np.flatnonzero(tids_int == tid)
        count = len(indices)
        if shared_trial_window is not None:
            tw = shared_trial_window
        else:
            assert per_trial_windows is not None
            tw = per_trial_windows[tid]
        tw_start, tw_end = tw
        trial_len = tw_end - tw_start

        # y category
        stim_label = stim_map.get(tid)
        y_cat[indices] = cat_map.get(stim_label, 0)

        # intrial time: resolve true trial start so windows clipping both ends are exact
        if full_trial is not None:
            if indices[0] == 0 and s_start > 0:
                first_pos = _find_trial_first_pos(full_trial, s_start, tid, s_start)
            else:
                first_pos = s_start + int(indices[0])
            offsets = (s_start + indices) - first_pos
        elif count < trial_len and indices[0] == 0:
            offsets = np.arange(count) + (trial_len - count)
        else:
            offsets = np.arange(count)
        intrial_time[indices] = (offsets + tw_start) / sfreq

    # --- baseline points (intrial_time < 0) fall back to "none" ---
    is_baseline = is_in_trial & (intrial_time < 0)
    y_cat[is_baseline] = 0

    tick_labels = ["none"] + [_truncate_label(s) for s in unique_stims]

    return is_in_trial, y_cat, intrial_time, tick_labels
