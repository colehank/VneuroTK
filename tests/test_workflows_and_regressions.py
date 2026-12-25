"""Core workflow and regression tests for BaseData, NeuroData, and I/O paths."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import h5py
import numpy as np
import pandas as pd
import pytest

import vneurotk as vnt
from vneurotk.core import BaseData
from vneurotk.io import BasePath, BIDSPath, EphysPath, MNEPath, VTKPath
from vneurotk.io import ephys as ephys_mod
from vneurotk.io import path as path_mod
from vneurotk.vision.representation.visual_representations import VisualRepresentation, VisualRepresentations


def _attach_vision(bd: BaseData, stim_ids, values) -> None:
    bd.vision.add(
        VisualRepresentations(
            [
                VisualRepresentation(
                    model="m",
                    module_name="feat",
                    module_type="Linear",
                    stim_ids=stim_ids,
                    array=np.asarray(values, dtype=np.float32),
                )
            ]
        )
    )


class TestFromMNE:
    def test_from_mne_raw_lazy_and_eager(self):
        raw_arr = np.arange(20, dtype=np.float32).reshape(2, 10)
        calls: list[int] = []

        class FakeRaw:
            info = {"sfreq": 100.0, "ch_names": ["eeg0", "eeg1"], "highpass": 0.5, "lowpass": 40.0}
            n_times = 10

            def get_data(self):
                calls.append(1)
                return raw_arr

        lazy_bd = BaseData.from_mne(FakeRaw(), preload=False, source_file="sub-01_raw.fif")
        assert lazy_bd.data_mode == "continuous"
        assert lazy_bd._neuro is None
        assert lazy_bd.ntime == 10
        assert lazy_bd.nchan == 2
        assert lazy_bd.neuro_info["ch_names"] == ["eeg0", "eeg1"]
        assert lazy_bd.neuro_info["source_file"] == "sub-01_raw.fif"
        assert calls == []
        np.testing.assert_array_equal(lazy_bd.neuro.data, raw_arr.T)
        assert calls == [1]

        eager_bd = BaseData.from_mne(FakeRaw(), preload=True)
        assert eager_bd._neuro is not None
        np.testing.assert_array_equal(eager_bd.neuro.data, raw_arr.T)
        assert calls == [1, 1]

    def test_from_mne_epochs_duck_typed(self):
        epoch_arr = np.arange(48, dtype=np.float32).reshape(3, 2, 8)

        class FakeEpochs:
            info = {"sfreq": 100.0, "ch_names": ["ch0", "ch1"], "highpass": 0.1, "lowpass": 30.0}
            times = np.linspace(-0.02, 0.05, 8)
            events = np.array([[10, 0, 101], [30, 0, 102], [50, 0, 101]])
            event_id = {"face": 101, "scene": 102}

            def get_data(self):
                return epoch_arr

        bd = BaseData.from_mne(FakeEpochs(), source_file="epochs.fif")
        assert bd.data_mode == "epochs"
        assert bd.configured is True
        assert bd.neuro.shape == (3, 8, 2)
        np.testing.assert_array_equal(bd.neuro.data, np.transpose(epoch_arr, (0, 2, 1)))
        np.testing.assert_array_equal(bd.trial_stim_ids, [101, 102, 101])
        expected_onset = int(np.argmin(np.abs(FakeEpochs.times)))
        np.testing.assert_array_equal(bd.vision_onsets, [expected_onset] * 3)

    def test_from_mne_rejects_invalid_object(self):
        with pytest.raises(TypeError, match="Expected an MNE Raw or Epochs object"):
            BaseData.from_mne(object())

    @pytest.mark.skipif(importlib.util.find_spec("mne") is None, reason="mne is not installed")
    def test_from_mne_real_mne_objects(self):
        import mne

        info = mne.create_info(["c0", "c1"], sfreq=100.0, ch_types="eeg")
        raw = mne.io.RawArray(np.zeros((2, 200)), info, verbose=False)
        bd = BaseData.from_mne(raw, preload=True)
        assert bd.neuro.shape == (200, 2)


class TestSelectTrials:
    def _make_epochs(self) -> BaseData:
        neuro = np.arange(4 * 5 * 2, dtype=np.float32).reshape(4, 5, 2)
        bd = BaseData.for_epochs(neuro, {"sfreq": 100.0, "ch_names": ["c0", "c1"]})
        bd.configure(stim_ids=[1, 2, 3, 2], vision_onsets=np.array([1, 2, 1, 3]))
        bd.trial_meta = pd.DataFrame({"cond": ["a", "b", "c", "d"]})
        _attach_vision(bd, [1, 2, 3], [[10.0], [20.0], [30.0]])
        return bd

    def test_select_trials_bool_mask_int_indices_and_slice(self):
        bd = self._make_epochs()

        sub_mask = bd.select_trials([True, False, True, False])
        assert sub_mask.trial_stim_ids.tolist() == [1, 3]
        assert sub_mask.trial_meta["cond"].tolist() == ["a", "c"]
        assert sub_mask.vision_info == {"n_stim": 2, "stim_ids": [1, 3]}
        assert sub_mask.trial_info == {"baseline": [[-1, 0], [-1, 0]], "trial_window": [[-1, 4], [-1, 4]]}
        np.testing.assert_array_equal(sub_mask.vision.output_order, [1, 3])
        np.testing.assert_array_equal(sub_mask.vision["feat"], [[10.0], [30.0]])

        sub_idx = bd.select_trials([3, 0])
        assert sub_idx.trial_stim_ids.tolist() == [2, 1]
        np.testing.assert_array_equal(sub_idx.vision_onsets, [3, 1])
        assert sub_idx.trial_meta["cond"].tolist() == ["d", "a"]

        sub_slice = bd.select_trials(slice(1, 3))
        assert sub_slice.trial_stim_ids.tolist() == [2, 3]
        assert sub_slice.neuro.shape == (2, 5, 2)

    def test_select_trials_empty_selection_rejected(self):
        bd = self._make_epochs()
        with pytest.raises(ValueError, match="at least one trial"):
            bd.select_trials([])


class TestPickChannels:
    def test_pick_channels_by_name_and_index(self):
        neuro = np.arange(30, dtype=np.float32).reshape(10, 3)
        bd = BaseData.for_continuous(neuro, {"sfreq": 100.0, "ch_names": ["a", "b", "c"]})
        bd.configure(stim_ids=[1], trial_window=[-1, 2], vision_onsets=np.array([4]))

        by_name = bd.pick_channels(["c", "a"])
        assert by_name.neuro_info["ch_names"] == ["c", "a"]
        assert by_name.neuro_info["shape"] == (10, 2)
        np.testing.assert_array_equal(by_name.neuro.data, neuro[:, [2, 0]])

        by_idx = bd.pick_channels([1])
        assert by_idx.neuro_info["ch_names"] == ["b"]
        assert by_idx.nchan == 1

    def test_pick_channels_rejects_unknown_and_empty(self):
        bd = BaseData.for_continuous(np.zeros((10, 2)), {"sfreq": 100.0, "ch_names": ["a", "b"]})
        with pytest.raises(ValueError, match="Unknown channel"):
            bd.pick_channels(["a", "missing"])
        with pytest.raises(ValueError, match="at least one channel"):
            bd.pick_channels([])


class TestModeConversions:
    def test_to_epochs_from_continuous_preserves_state_and_vision(self):
        neuro = np.arange(100, dtype=np.float32).reshape(50, 2)
        bd = BaseData.for_continuous(neuro, {"sfreq": 100.0, "ch_names": ["c0", "c1"]})
        bd.configure(stim_ids=[1, 2], trial_window=[-3, 5], vision_onsets=np.array([10, 14]))
        bd.trial_meta = pd.DataFrame({"label": ["x", "y"]})
        _attach_vision(bd, [1, 2], [[10.0], [20.0]])

        ep = bd.to_epochs()
        assert ep.data_mode == "epochs"
        assert ep.neuro.shape == (2, 8, 2)
        np.testing.assert_array_equal(ep.neuro.data[0], neuro[7:15])
        np.testing.assert_array_equal(ep.neuro.data[1], neuro[11:19])
        np.testing.assert_array_equal(ep.vision_onsets, [3, 3])
        np.testing.assert_array_equal(ep.trial_stim_ids, [1, 2])
        assert ep.trial_meta["label"].tolist() == ["x", "y"]
        assert ep.vision_info == bd.vision_info
        assert ep.trial_info == bd.trial_info
        np.testing.assert_array_equal(ep.vision["feat"], [[10.0], [20.0]])

    def test_to_epochs_rejects_unequal_trial_lengths(self):
        bd = BaseData.for_continuous(np.zeros((50, 2)), {"sfreq": 100.0})
        bd.configure(stim_ids=[1, 2], trial_window=[-2, 3], vision_onsets=np.array([10, 30]))
        bd.trial_ends = np.array([13, 35], dtype=np.int64)
        with pytest.raises(ValueError, match="unequal lengths"):
            bd.to_epochs()

    def test_to_patterns_reducers_and_units_without_sfreq(self):
        neuro = np.arange(2 * 6 * 2, dtype=np.float32).reshape(2, 6, 2)
        bd = BaseData.for_epochs(neuro, {"ch_names": ["c0", "c1"]})
        bd.configure(stim_ids=[1, 2], vision_onsets=np.array([2, 2]))

        pat_mean = bd.to_patterns(window=(0, 3), unit="samples", reducer="mean")
        assert pat_mean.data_mode == "patterns"
        np.testing.assert_allclose(pat_mean.neuro.data, neuro[:, 2:5, :].mean(axis=1))

        pat_med = bd.to_patterns(window=(0, 3), unit="samples", reducer="median")
        np.testing.assert_allclose(pat_med.neuro.data, np.median(neuro[:, 2:5, :], axis=1))

        pat_sum = bd.to_patterns(window=(0, 3), unit="samples", reducer="sum")
        np.testing.assert_allclose(pat_sum.neuro.data, neuro[:, 2:5, :].sum(axis=1))

        bd.neuro_info["sfreq"] = 10.0
        pat_sec = bd.to_patterns(window=(0, 0.3), unit="seconds", reducer="mean")
        np.testing.assert_allclose(pat_sec.neuro.data, neuro[:, 2:5, :].mean(axis=1))

    def test_average_by_stimulus_patterns_and_heterogeneous_ids(self):
        ids = [True, 1, True, "1", 1]
        data = np.array([[2.0], [10.0], [6.0], [100.0], [20.0]], dtype=np.float32)
        meta = pd.DataFrame({"stim_index": pd.Series(ids, dtype=object)})
        bd = BaseData.for_patterns(data, {"ch_names": ["c0"]}, trial_meta=meta)

        avg = bd.average_by_stimulus()
        assert avg.data_mode == "patterns"
        result_ids = avg.trial_meta["stim_index"].tolist()
        assert result_ids == [True, 1, "1"]
        assert [type(x) for x in result_ids] == [bool, int, str]
        assert avg.trial_meta["n_repeats"].tolist() == [2, 2, 1]
        np.testing.assert_allclose(avg.neuro.data[:, 0], [4.0, 15.0, 100.0])


class TestConfigureUnitAndAtomicity:
    def test_configure_explicit_unit_disambiguates_integer_window(self):
        neuro = np.zeros((2000, 2), dtype=np.float32)
        bd_sec = BaseData.for_continuous(neuro, {"sfreq": 100.0})
        bd_sec.configure(stim_ids=[1], trial_window=[-5, 10], vision_onsets=np.array([600]), unit="seconds")
        np.testing.assert_array_equal(bd_sec.trial_starts, [100])
        np.testing.assert_array_equal(bd_sec.trial_ends, [1600])

        bd_smp = BaseData.for_continuous(neuro, {"sfreq": 100.0})
        bd_smp.configure(stim_ids=[1], trial_window=[-5, 10], vision_onsets=np.array([600]), unit="samples")
        np.testing.assert_array_equal(bd_smp.trial_starts, [595])
        np.testing.assert_array_equal(bd_smp.trial_ends, [610])

    def test_configure_atomicity_when_vision_db_validation_fails(self):
        bd = BaseData.for_continuous(np.zeros((100, 2)), {"sfreq": 100.0})
        with pytest.raises(ValueError, match="missing"):
            bd.configure(
                stim_ids=[1, 2],
                trial_window=[-5, 5],
                vision_onsets=np.array([20, 50]),
                vision_db={1: np.zeros((2, 2, 3), dtype=np.uint8)},
            )
        assert bd.configured is False
        assert bd.trial_starts is None
        assert bd.vision_info is None


class TestNeuroDataAndLazyNTimepoints:
    def test_n_timepoints_does_not_trigger_lazy_loader_and_handles_zero_trials(self):
        called = False

        def fail_loader() -> np.ndarray:
            nonlocal called
            called = True
            raise AssertionError("lazy loader must not be invoked")

        bd = BaseData.for_epochs(neuro=None, neuro_info={"sfreq": 100.0, "shape": (4, 12, 3)})
        bd.set_neuro_loader(fail_loader)
        assert bd.n_timepoints == 12
        assert called is False

        bd_empty = BaseData.for_continuous(
            neuro=np.zeros((10, 2)),
            neuro_info={"sfreq": 100.0},
            trial_starts=np.array([], dtype=np.int64),
            trial_ends=np.array([], dtype=np.int64),
        )
        assert bd_empty.n_timepoints == 0

    def test_neuro_data_len_getitem_and_numpy2_array_protocol(self):
        arr = np.arange(20, dtype=np.float32).reshape(10, 2)
        bd = BaseData.for_continuous(arr, {"sfreq": 100.0})
        nd = bd.neuro

        assert len(nd) == 10
        np.testing.assert_array_equal(nd[2:5], arr[2:5])
        assert np.shares_memory(nd.__array__(copy=False), arr)
        copied = np.array(nd, copy=True)
        assert not np.shares_memory(copied, arr)
        np.testing.assert_array_equal(copied, arr)
        np.testing.assert_array_equal(np.asarray(nd), arr)
        with pytest.raises(ValueError, match="without copying"):
            nd.__array__(dtype=np.float64, copy=False)


class TestPathAndEphysRegressions:
    def test_basepath_hierarchy_and_ephyspath_identity(self):
        assert issubclass(VTKPath, BasePath)
        assert issubclass(MNEPath, BasePath)
        assert issubclass(BIDSPath, BasePath)
        assert issubclass(EphysPath, BasePath)
        assert ephys_mod.EphysPath is path_mod.EphysPath

    def test_mnepath_supports_desc(self):
        p = MNEPath(root=Path("/mne"), subject="01", task="vis", desc="clean", suffix="raw", extension=".fif")
        assert p.fpath.name == "sub-01_task-vis_desc-clean_raw.fif"

    def test_bidspath_dynamic_update_with_desc(self, monkeypatch):
        import sys

        captured: list[dict] = []

        class FakeMNEBIDSPath:
            def __init__(self, **kwargs):
                captured.append(dict(kwargs))
                self.kwargs = kwargs
                desc = f"_desc-{kwargs['description']}" if kwargs.get("description") else ""
                self.fpath = (
                    Path(kwargs["root"])
                    / f"sub-{kwargs['subject']}_task-{kwargs['task']}{desc}_{kwargs['suffix']}.{kwargs['extension']}"
                )

        fake_mod = ModuleType("mne_bids")
        fake_mod.__dict__["BIDSPath"] = FakeMNEBIDSPath
        monkeypatch.setitem(sys.modules, "mne_bids", fake_mod)

        bp = BIDSPath(root=Path("/bids"), subject="01", task="vis", desc="proc", suffix="meg", extension="fif")
        assert "desc-proc" in str(bp.bids_path.fpath)
        bp.desc = "ica"
        assert "desc-ica" in str(bp.bids_path.fpath)
        assert "desc-ica" in str(bp.fpath)
        assert captured[-1]["description"] == "ica"

    def test_ephys_pre_stim_ms_scaling_and_record_length_mismatch(self, tmp_path):
        session_id = "251024_Test_nsd_MSB"
        sess_dir = tmp_path / "sessions" / session_id
        sess_dir.mkdir(parents=True)

        raster_path = sess_dir / f"TrialRaster_{session_id}.h5"
        with h5py.File(raster_path, "w") as f:
            f.attrs["original_shape"] = [2, 3, 250]  # (units, trials, timebins)
            f.attrs["dtype"] = "float32"
            meta = f.create_group("metadata")
            meta.attrs["sampling_rate"] = 500
            meta.attrs["pre_stim_ms"] = 200
            f.create_dataset("row", data=np.array([0], dtype=np.int32))
            f.create_dataset("col", data=np.array([0], dtype=np.int32))
            f.create_dataset("data", data=np.array([1.0], dtype=np.float32))

        pd.DataFrame({"stim_index": [10, 20, 10]}).to_csv(sess_dir / f"TrialRecord_{session_id}.csv", index=False)
        pd.DataFrame({"id": ["u0", "u1"]}).to_csv(sess_dir / f"UnitProp_{session_id}.csv", index=False)

        epath = EphysPath(root=tmp_path, session_id=session_id, dtype="TrialRaster")
        bd = vnt.read(epath)
        np.testing.assert_array_equal(bd.vision_onsets, [100, 100, 100])
        assert bd.trial_info == {"baseline": [-100, 0], "trial_window": [-100, 150]}

        pd.DataFrame({"stim_index": [10, 20]}).to_csv(sess_dir / f"TrialRecord_{session_id}.csv", index=False)
        with pytest.raises(ValueError, match="does not match raster trial count"):
            vnt.read(epath)

    def test_read_fif_raises_clear_value_error(self, tmp_path):
        fif = tmp_path / "foo.fif"
        fif.write_bytes(b"placeholder")
        with pytest.raises(ValueError, match=r"MNEPath.*BaseData\.from_mne"):
            vnt.read(fif)
