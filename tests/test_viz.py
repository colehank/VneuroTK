"""Tests for the optional visualization feature stack."""

from __future__ import annotations

import importlib.util
import os

import numpy as np
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

pytestmark = [
    pytest.mark.viz,
    pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="matplotlib is not installed"),
]


def test_plot_data_returns_figure():
    from matplotlib import pyplot as plt
    from matplotlib.figure import Figure

    from vneurotk.viz import plot_data

    neuro = np.arange(40, dtype=float).reshape(20, 2)
    visual = np.array([None] * 5 + ["stim"] * 5 + [None] * 10, dtype=object)

    figure = plot_data(neuro, visual, sfreq=10.0, window=(0, 20))

    assert isinstance(figure, Figure)
    assert len(figure.axes) >= 2
    plt.close(figure)


def test_unconfigured_continuous_plot_has_no_stimulus_category():
    from matplotlib import pyplot as plt

    from vneurotk import BaseData

    data = BaseData.for_continuous(np.ones((20, 2)), {"sfreq": 10.0})

    figure = data.plot(window=(0, 20))

    assert [tick.get_text() for tick in figure.axes[0].get_yticklabels()] == ["none"]
    plt.close(figure)


def test_pattern_data_cannot_be_plotted_as_a_recording():
    from vneurotk import BaseData

    data = BaseData.for_patterns(np.ones((4, 2)))

    with pytest.raises(ValueError, match="no time axis"):
        data.plot()


def test_plot_data_validates_aligned_inputs_and_sampling_frequency():
    from vneurotk.viz import plot_data

    neuro = np.ones((20, 2))
    labels = np.full(20, None, dtype=object)

    with pytest.raises(ValueError, match="two-dimensional"):
        plot_data(neuro[:, 0], labels, sfreq=10.0)
    with pytest.raises(ValueError, match="same number of samples"):
        plot_data(neuro, labels[:-1], sfreq=10.0)
    with pytest.raises(ValueError, match="positive and finite"):
        plot_data(neuro, labels, sfreq=0.0)


def test_plot_data_validates_display_window():
    from vneurotk.viz import plot_data

    neuro = np.ones((20, 2))
    labels = np.full(20, None, dtype=object)

    with pytest.raises(ValueError, match="start before end"):
        plot_data(neuro, labels, sfreq=10.0, window=(10, 5))
    with pytest.raises(ValueError, match="does not contain any samples"):
        plot_data(neuro, labels, sfreq=10.0, window=(30, 40))


def test_plot_data_requires_paired_trial_annotations():
    from vneurotk.viz import plot_data

    neuro = np.ones((20, 2))
    labels = np.full(20, None, dtype=object)
    trial = np.full(20, None, dtype=object)

    with pytest.raises(ValueError, match="provided together"):
        plot_data(neuro, labels, sfreq=10.0, trial=trial)


def test_plot_data_with_trial_annotations():
    from matplotlib import pyplot as plt

    from vneurotk.viz import plot_data

    neuro = np.ones((20, 2))
    visual = np.array([None] * 7 + ["stim"] + [None] * 12, dtype=object)
    trial = np.array([None] * 5 + [1] * 5 + [None] * 10, dtype=object)

    figure = plot_data(neuro, visual, sfreq=10.0, trial=trial, trial_window=[-2, 3], window=(0, 20))

    assert figure.axes[0].get_title(loc="left") == "Trial setting"
    plt.close(figure)


def test_epochs_varying_onsets_plot_relative_to_each_trial_onset():
    from matplotlib import pyplot as plt

    from vneurotk import BaseData

    data = BaseData.for_epochs(np.ones((3, 10, 2)), {"sfreq": 10.0})
    data.configure(stim_ids=["a", "b", "c"], vision_onsets=np.array([2, 4, 7]))

    figure = data.plot(window=(0, 30))

    stimulus_axis = figure.axes[0]
    trial_points = stimulus_axis.collections[-1]
    relative_times = np.asarray(trial_points.get_array())
    np.testing.assert_allclose(
        relative_times,
        np.concatenate(
            [
                np.arange(-2, 8) / 10,
                np.arange(-4, 6) / 10,
                np.arange(-7, 3) / 10,
            ]
        ),
    )
    plt.close(figure)


def test_plot_data_accepts_numpy_float_window_as_seconds():
    from matplotlib import pyplot as plt

    from vneurotk.viz import plot_data

    neuro = np.ones((20, 2))
    visual = np.full(20, None, dtype=object)

    figure = plot_data(neuro, visual, sfreq=10.0, window=(np.float64(0.2), np.float64(0.8)))

    neural_axis = next(axis for axis in figure.axes if axis.get_title(loc="left") == "Neural Activity")
    image = neural_axis.images[0]
    assert np.asarray(image.get_array()).shape == (2, 6)
    plt.close(figure)


def test_literal_none_and_nan_string_labels_are_not_dropped():
    from matplotlib import pyplot as plt

    from vneurotk.viz import plot_data

    neuro = np.ones((10, 2))
    visual = np.array([None, "none", "nan", "", np.nan, "cat", None, None, None, None], dtype=object)

    figure = plot_data(neuro, visual, sfreq=10.0, window=(0, 10))
    tick_labels = [tick.get_text() for tick in figure.axes[0].get_yticklabels()]
    assert "non.." in tick_labels[1:]
    assert "nan" in tick_labels[1:]
    assert "cat" in tick_labels[1:]
    plt.close(figure)


def test_single_baseline_point_does_not_divide_by_zero():
    from matplotlib import pyplot as plt

    from vneurotk.viz import plot_data

    neuro = np.ones((10, 2))
    figure = plot_data(
        neuro,
        visual=None,
        sfreq=1000.0,
        window=(0, 10),
        trial_starts=np.array([2]),
        trial_ends=np.array([3]),
        vision_onsets=np.array([3]),
        trial_stim_ids=np.array(["a"]),
    )
    assert len(figure.axes) >= 2
    plt.close(figure)


def test_single_sample_window_has_nondegenerate_extent():
    from matplotlib import pyplot as plt

    from vneurotk.viz import plot_data

    neuro = np.ones((10, 2))
    figure = plot_data(neuro, visual=None, sfreq=10.0, window=(3, 4))
    neural_axis = next(axis for axis in figure.axes if axis.get_title(loc="left") == "Neural Activity")
    extent = neural_axis.images[0].get_extent()
    assert extent[1] > extent[0]
    plt.close(figure)


def test_post_onset_trial_window_and_dual_clipped_trials():
    from matplotlib import pyplot as plt

    from vneurotk.viz import plot_data

    neuro = np.arange(100, dtype=float).reshape(50, 2)
    figure = plot_data(
        neuro,
        visual=None,
        sfreq=10.0,
        window=(10, 20),
        trial_starts=np.array([5, 12]),
        trial_ends=np.array([35, 18]),
        vision_onsets=np.array([2, 10]),
        trial_stim_ids=np.array(["wide", "post"]),
    )
    tick_labels = [tick.get_text() for tick in figure.axes[0].get_yticklabels()]
    assert "wid.." in tick_labels
    assert "pos.." in tick_labels
    plt.close(figure)


def test_overlapping_continuous_trials_plot_via_basedata_and_plot_data():
    from matplotlib import pyplot as plt

    from vneurotk import BaseData
    from vneurotk.viz import plot_data

    neuro = np.arange(200, dtype=float).reshape(100, 2)
    bd = BaseData.for_continuous(neuro, {"sfreq": 100.0})
    bd.configure(stim_ids=["a", "b"], trial_window=[-5, 10], vision_onsets=np.array([20, 25]))

    fig1 = bd.plot(window=(0, 50))
    assert len(fig1.axes) >= 2
    plt.close(fig1)

    fig2 = plot_data(
        neuro,
        visual=None,
        sfreq=100.0,
        window=(0, 50),
        trial_starts=bd.trial_starts,
        trial_ends=bd.trial_ends,
        vision_onsets=bd.vision_onsets,
        trial_stim_ids=bd.trial_stim_ids,
    )
    assert len(fig2.axes) >= 2
    plt.close(fig2)


def test_explicit_unit_seconds_and_samples():
    from matplotlib import pyplot as plt

    from vneurotk.viz import plot_data

    neuro = np.ones((200, 2))
    fig_sec = plot_data(neuro, visual=None, sfreq=100.0, window=(0, 1), unit="seconds")
    neural_sec = next(axis for axis in fig_sec.axes if axis.get_title(loc="left") == "Neural Activity")
    assert np.asarray(neural_sec.images[0].get_array()).shape == (2, 100)
    plt.close(fig_sec)

    fig_smp = plot_data(neuro, visual=None, sfreq=100.0, window=(0, 10), unit="samples")
    neural_smp = next(axis for axis in fig_smp.axes if axis.get_title(loc="left") == "Neural Activity")
    assert np.asarray(neural_smp.images[0].get_array()).shape == (2, 10)
    plt.close(fig_smp)


def test_onset_point_uses_active_colormap_never_baseline_color():
    """Exact onset (t == 0.0) must never receive baseline black due to colormap bin rounding."""
    from matplotlib import colors as mcolors
    from matplotlib import pyplot as plt

    from vneurotk import BaseData

    # Reproduces [-0.20, 0.59] where round(0.20 / 0.79 * 256) = 65 > floor(...) = 64
    neuro = np.ones((400, 2), dtype=float)
    bd = BaseData.for_continuous(neuro, {"sfreq": 100.0})
    bd.configure(stim_ids=["grating", "checkerboard"], vision_onsets=np.array([100, 260]), trial_window=[-0.2, 0.6])

    fig = bd.plot(window=(0, 400), cmap_ontime="summer", color_offtime="black")
    sc = fig.axes[0].collections[-1]
    rel_times = np.asarray(sc.get_array())
    rgba = sc.to_rgba(rel_times)

    baseline_rgba = np.asarray(mcolors.to_rgba("black"))
    active_zero_rgba = np.asarray(plt.get_cmap("summer")(0.0))

    neg_mask = rel_times < 0
    zero_mask = rel_times == 0
    pos_mask = rel_times >= 0
    assert np.any(neg_mask) and np.any(zero_mask)

    # Every t < 0 point is pure baseline black
    np.testing.assert_allclose(rgba[neg_mask], np.broadcast_to(baseline_rgba, rgba[neg_mask].shape))
    # Every exact onset t == 0.0 point is pure active_cmap(0.0), never black
    np.testing.assert_allclose(rgba[zero_mask], np.broadcast_to(active_zero_rgba, rgba[zero_mask].shape))
    # No t >= 0 point is painted baseline black
    assert not np.any(np.all(np.isclose(rgba[pos_mask], baseline_rgba), axis=1))
    # Off-trial samples are omitted so only the single in-trial collection is drawn
    assert len(fig.axes[0].collections) == 1
    plt.close(fig)


def test_off_trial_points_are_not_drawn():
    """Unconfigured or off-trial gaps should not render scatter points."""
    from matplotlib import pyplot as plt

    from vneurotk import BaseData

    unconfigured = BaseData.for_continuous(np.ones((20, 2)), {"sfreq": 10.0})
    fig_empty = unconfigured.plot(window=(0, 20))
    assert len(fig_empty.axes[0].collections) == 0
    plt.close(fig_empty)
