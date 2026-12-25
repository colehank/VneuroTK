"""Joint Data Object — the top-level container for VneuroTK.

This module provides :class:`BaseData`, which couples a neural Recording
(time-series, trial structure) with a Stimulus Set and optional Visual
Representations.  Neither a purely neural concept nor a visual one — it is
the entity that links both domains together for a single experiment unit.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, TypeAlias, cast

import numpy as np
from loguru import logger

from vneurotk.core.info import Info
from vneurotk.core.metadata import NeuroInfo, TrialInfo, VisionInfo
from vneurotk.core.stimulus import StimulusSet, _coerce_scalar_array, _scalar_identity
from vneurotk.neuro.base import NeuroData
from vneurotk.neuro.trial import (
    TrialStructure,
    _build_vision_info,
    _stim_labels_continuous,
    _stim_labels_epochs,
    _trial_array_continuous,
    _trial_array_epochs,
    _window_to_samples,
    build_trial_structure_continuous,
    build_trial_structure_epochs,
    validate_trial_structure_state,
)

NeuroLoader = Callable[[], np.ndarray]  # lazy loader contract
DataMode: TypeAlias = Literal["continuous", "epochs", "patterns"]
_VALID_DATA_MODES = frozenset(("continuous", "epochs", "patterns"))


class BaseData:
    """Unified container for neural data, stimulus labels, and trial structure.

    Parameters
    ----------
    neuro : np.ndarray | None
        Neural data array.  ``None`` when using lazy loading.
        Shape ``(ntime, nchan)`` → ``data_mode="continuous"``;
        ``(n_trials, n_timebins, nchan)`` → ``data_mode="epochs"``;
        ``(n, nchan)`` with ``data_mode="patterns"`` for aggregated data.
    neuro_info : dict
        Mutable dictionary compatible with :class:`NeuroInfo`. ``sfreq`` is
        required for time-based operations. Optional keys include ``ch_names``,
        ``highpass``, ``lowpass``, ``source_file``, and ``shape``.
    stim_labels : np.ndarray | None
        Internal stimulus-label array of shape ``(ntime,)`` or
        ``(n_trials, n_timebins)``.  ``np.nan`` at non-stimulus timepoints,
        stimulus ID at onset timepoints.  Not exposed directly; use
        :attr:`trial_stim_ids`.
    vision_info : dict | None
        Mutable dictionary compatible with :class:`VisionInfo`; commonly
        contains ``n_stim`` and ``stim_ids``.
    trial : np.ndarray | None
        Trial-ID array. Shape ``(ntime,)`` for continuous data or
        ``(n_trials, n_timebins)`` for epochs data; ``np.nan`` outside trials.
    trial_info : dict | None
        Mutable dictionary compatible with :class:`TrialInfo`; commonly
        contains ``baseline`` and ``trial_window``.
    trial_starts : np.ndarray | None
        Start sample indices per trial, shape ``(n_trials,)``.
    trial_ends : np.ndarray | None
        End sample indices per trial, shape ``(n_trials,)``.
    vision_onsets : np.ndarray | None
        Stimulus onset sample indices, shape ``(n_trials,)``.
    trial_meta : pd.DataFrame | None
        Per-trial metadata table.
    data_mode : str or None
        ``"continuous"`` for 2-D time-series ``(ntime, nchan)``,
        ``"epochs"`` for 3-D trial-epoched ``(n_trials, n_timebins, nchan)``,
        ``"patterns"`` for 2-D aggregated ``(n, nchan)``.
        ``None`` triggers auto-inference from ``neuro.ndim``
        (3-D → ``"epochs"``, 2-D → ``"continuous"``).
    trial_stim_ids : np.ndarray | None
        Compact per-trial stimulus IDs, shape ``(n_trials,)``.

    Examples
    --------
    >>> import numpy as np
    >>> neuro = np.random.randn(1000, 64)
    >>> info = dict(sfreq=250.0, ch_names=[f"ch{i}" for i in range(64)])
    >>> bd = BaseData(neuro, info)
    >>> bd
    BaseData(ntime=1000, nchan=64, n_trials=0, configured=False)
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        neuro: np.ndarray | None,
        neuro_info: dict[str, Any],
        stim_labels: np.ndarray | None = None,
        vision_info: dict[str, Any] | None = None,
        trial: np.ndarray | None = None,
        trial_info: dict[str, Any] | None = None,
        trial_starts: np.ndarray | None = None,
        trial_ends: np.ndarray | None = None,
        vision_onsets: np.ndarray | None = None,
        trial_meta: Any = None,
        data_mode: DataMode | None = None,
        trial_stim_ids: np.ndarray | None = None,
    ) -> None:
        self._neuro: np.ndarray | None = np.asarray(neuro) if neuro is not None else None
        self._neuro_loader: NeuroLoader | None = None
        self.neuro_info: NeuroInfo = cast(NeuroInfo, neuro_info)

        self._trial_stim_ids: np.ndarray | None = (
            _coerce_scalar_array(trial_stim_ids, copy=True) if trial_stim_ids is not None else None
        )
        self._stim_labels: np.ndarray | None = stim_labels
        self.vision_info: VisionInfo | None = cast(VisionInfo | None, vision_info)
        self._trial: np.ndarray | None = trial
        self.trial_info: TrialInfo | None = cast(TrialInfo | None, trial_info)
        self.trial_starts = trial_starts
        self.trial_ends = trial_ends
        self.vision_onsets = vision_onsets
        self.trial_meta = trial_meta

        self.data_mode: DataMode = self._infer_data_mode(self._neuro, data_mode)
        self._vision_data: Any = None

        logger.debug("BaseData created: ntime={}, nchan={}", self.ntime, self.nchan)

    @classmethod
    def for_continuous(
        cls,
        neuro: np.ndarray | None = None,
        neuro_info: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> BaseData:
        """Factory for continuous (2-D time-series) recordings.

        Parameters
        ----------
        neuro : np.ndarray or None
            Neural data, shape ``(ntime, nchan)``.  Pass ``None`` when
            using lazy loading via :meth:`set_neuro_loader`.
        neuro_info : dict or None
            Metadata dict; ``sfreq`` key is required for most operations.
        **kwargs
            Any other :class:`BaseData` constructor parameters
            (e.g. ``stim_labels``, ``trial_info``).

        Returns
        -------
        BaseData
        """
        return cls(neuro=neuro, neuro_info=neuro_info or {}, data_mode="continuous", **kwargs)

    @classmethod
    def for_epochs(
        cls,
        neuro: np.ndarray | None = None,
        neuro_info: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> BaseData:
        """Factory for pre-epoched recordings.

        Parameters
        ----------
        neuro : np.ndarray or None
            Neural data, shape ``(n_trials, n_timebins, nchan)``.
            Pass ``None`` when using lazy loading.
        neuro_info : dict or None
            Metadata dict; ``sfreq`` key is required for most operations.
        **kwargs
            Any other :class:`BaseData` constructor parameters.

        Returns
        -------
        BaseData
        """
        return cls(neuro=neuro, neuro_info=neuro_info or {}, data_mode="epochs", **kwargs)

    @classmethod
    def for_patterns(
        cls,
        neuro: np.ndarray | None = None,
        neuro_info: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> BaseData:
        """Factory for row-level response patterns.

        Pattern rows are valid without trial arrays.  Pass ``trial_meta`` with a
        ``stim_index`` column when rows have explicit stimulus identities and
        should align to vision features.
        """
        return cls(neuro=neuro, neuro_info=neuro_info or {}, data_mode="patterns", **kwargs)

    @classmethod
    def from_mne(
        cls,
        raw_or_epochs: Any,
        *,
        preload: bool = False,
        stim_ids: Any = None,
        source_file: str | None = None,
    ) -> BaseData:
        """Construct a :class:`BaseData` from an MNE ``Raw`` or ``Epochs`` object.

        Uses duck typing so ``mne`` is not imported at module load time.

        Parameters
        ----------
        raw_or_epochs : mne.io.BaseRaw | mne.BaseEpochs
            In-memory MNE Raw or Epochs instance.
        preload : bool, default=False
            For ``Raw`` objects, load data eagerly when ``True`` or wrap with
            :class:`~vneurotk.io.loader.LazyNeuroLoader` when ``False``.
        stim_ids : array-like or None
            Optional per-trial stimulus IDs for ``Epochs`` objects. When
            omitted, event codes from ``epochs.events[:, 2]`` are used if
            available.
        source_file : str or None
            Optional source filename stored in ``neuro_info['source_file']``.

        Returns
        -------
        BaseData
        """
        is_epochs = (
            getattr(raw_or_epochs, "events", None) is not None
            and isinstance(getattr(raw_or_epochs, "event_id", None), dict)
            and hasattr(raw_or_epochs, "times")
            and hasattr(raw_or_epochs, "get_data")
        )
        if not is_epochs and not (hasattr(raw_or_epochs, "get_data") and hasattr(raw_or_epochs, "info")):
            raise TypeError("Expected an MNE Raw or Epochs object.")

        info = raw_or_epochs.info
        ch_names = list(info.get("ch_names", []))
        neuro_info: dict[str, Any] = {
            "sfreq": float(info["sfreq"]),
            "ch_names": ch_names,
            "highpass": info.get("highpass"),
            "lowpass": info.get("lowpass"),
        }
        if source_file is not None:
            neuro_info["source_file"] = str(source_file)

        if is_epochs:
            raw_data = np.asarray(raw_or_epochs.get_data())
            if raw_data.ndim != 3:
                raise ValueError(f"Expected 3-D Epochs data (n_trials, n_chan, n_time), got shape {raw_data.shape}.")
            data = np.transpose(raw_data, (0, 2, 1))
            neuro_info["shape"] = data.shape
            bd = cls.for_epochs(neuro=data, neuro_info=neuro_info)

            times = np.asarray(raw_or_epochs.times)
            if len(times) > 0 and times[0] <= 0.0 <= times[-1]:
                onset_idx = int(np.argmin(np.abs(times)))
            else:
                onset_idx = 0

            epoch_stim_ids = stim_ids
            if epoch_stim_ids is None and raw_or_epochs.events is not None:
                events = np.asarray(raw_or_epochs.events)
                if events.ndim == 2 and events.shape[0] == data.shape[0] and events.shape[1] >= 3:
                    epoch_stim_ids = events[:, 2]

            if epoch_stim_ids is not None:
                bd.configure(
                    stim_ids=epoch_stim_ids,
                    vision_onsets=np.full(data.shape[0], onset_idx, dtype=np.int64),
                )
            return bd

        if preload:
            data = np.asarray(raw_or_epochs.get_data()).T
            neuro_info["shape"] = data.shape
            return cls.for_continuous(neuro=data, neuro_info=neuro_info)

        raw_n_times = getattr(raw_or_epochs, "n_times", None)
        if raw_n_times is None and hasattr(raw_or_epochs, "times"):
            raw_n_times = len(raw_or_epochs.times)
        n_times = int(raw_n_times or 0)
        neuro_info["shape"] = (n_times, len(ch_names))
        from vneurotk.io.loader import LazyNeuroLoader

        bd = cls.for_continuous(neuro=None, neuro_info=neuro_info)
        bd.set_neuro_loader(LazyNeuroLoader(lambda _raw=raw_or_epochs: np.asarray(_raw.get_data()).T))
        return bd

    # ------------------------------------------------------------------
    # neuro property (lazy loading)
    # ------------------------------------------------------------------

    @property
    def neuro(self) -> NeuroData:
        """Neural data as a :class:`NeuroData`.

        Returns a :class:`~vneurotk.neuro.base.NeuroData` wrapper. Use
        :attr:`~vneurotk.neuro.base.NeuroData.data` for the underlying NumPy
        array; ``.epochs`` and ``.continuous`` provide trial-structured views.
        """
        if self._neuro is None and self._neuro_loader is not None:
            logger.info("Lazy-loading neuro data...")
            self._neuro = self._neuro_loader()
            self._neuro_loader = None
        if self._neuro is None:
            raise RuntimeError("neuro data is not available. Call .load() or set a neuro loader first.")
        return NeuroData(self._neuro, self.trial_starts, self.trial_ends, self.data_mode)

    @neuro.setter
    def neuro(self, value: np.ndarray | None) -> None:
        self._neuro = np.asarray(value) if value is not None else None
        self._neuro_loader = None

    def set_neuro_loader(self, loader: NeuroLoader) -> None:
        """Register a lazy loader for the neuro array.

        Parameters
        ----------
        loader : NeuroLoader
            Callable with no arguments that returns ``np.ndarray`` when called.
            The loader is invoked once on the first access of :attr:`neuro` and
            its result is cached.
        """
        self._neuro = None
        self._neuro_loader = loader

    # ------------------------------------------------------------------
    # Vision attachment
    # ------------------------------------------------------------------

    @property
    def vision(self) -> Any:
        """DNN feature store for this dataset.

        Returns a :class:`VisionData` with the following interface:

        - ``db``           — original stimulus image dict (``vision_db``).
        - ``output_order`` — per-onset stimulus IDs, shape ``(n_trials,)``.
        - ``meta``         — :class:`~pandas.DataFrame` with one row per stored
          :class:`~vneurotk.vision.representation.VisualRepresentation`.
        - ``vision[mask]`` — smart accessor: string / int / bool-mask index;
          single VR → aligned ``ndarray``; multiple VRs → ``VisualRepresentations``.

        Raises
        ------
        RuntimeError
            If :meth:`configure` has not been called yet.
        """
        if not self.configured:
            raise RuntimeError("BaseData is incomplete for its data_mode. Check .is_configured.")
        if self.data_mode == "patterns" and self._pattern_stim_ids() is None:
            raise RuntimeError(
                "Vision alignment for patterns requires explicit row stimulus IDs in trial_meta['stim_index']."
            )
        if self._vision_data is None:
            try:
                from vneurotk.vision.data import VisionData
            except ImportError as e:
                raise RuntimeError(
                    "Vision features require torch and transformers. Install them with: pip install 'vneurotk[vision]'"
                ) from e
            self._vision_data = VisionData(self.trial_stim_ids)
        return self._vision_data

    @property
    def has_vision(self) -> bool:
        """Whether any DNN features have been stored via :attr:`vision`.extract_from()."""
        return self._vision_data is not None and len(self._vision_data.meta) > 0

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    def _time_axis_index(self) -> int:
        """Return the axis index that corresponds to time samples.

        Returns
        -------
        int
            ``1`` for ``data_mode="epochs"`` (shape is ``(n_trials, n_timebins, n_chan)``);
            ``0`` otherwise (shape is ``(n_timebins, n_chan)``).
        """
        return 1 if self.data_mode == "epochs" else 0

    def _neuro_shape_dim(self, axis: int) -> int:
        """Return shape dimension *axis* from neuro array or neuro_info, else 0.

        Checks ``self._neuro`` first; falls back to ``neuro_info["shape"]``; returns
        ``0`` when neither is available.  Axis ``-1`` is supported.

        Parameters
        ----------
        axis : int
            Axis index to query (e.g. ``-1`` for channels, ``0``/``1`` for time).

        Returns
        -------
        int
        """
        if self._neuro is not None:
            return self._neuro.shape[axis]
        shape = self.neuro_info.get("shape")
        return shape[axis] if shape is not None else 0

    @property
    def ntime(self) -> int:
        """Number of time samples (first axis for continuous/patterns; second for epochs)."""
        return self._neuro_shape_dim(self._time_axis_index())

    @property
    def nchan(self) -> int:
        """Number of channels."""
        v = self._neuro_shape_dim(-1)
        if v:
            return v
        ch_names = self.neuro_info.get("ch_names")
        return len(ch_names) if ch_names is not None else 0

    @property
    def n_timepoints(self) -> int:
        """Time points per trial."""
        if self.data_mode == "epochs":
            return self._neuro_shape_dim(1)
        if self.trial_starts is not None and self.trial_ends is not None:
            if len(self.trial_starts) == 0:
                return 0
            return int(self.trial_ends[0] - self.trial_starts[0])
        return self.ntime

    @property
    def configured(self) -> bool:
        """Whether the state required by the active data mode is complete.

        Continuous and epochs recordings require the full trial structure.
        Patterns are already row-level responses, so a two-dimensional neuro
        array (or declared lazy shape) is sufficient; row stimulus IDs are
        optional and only enable vision alignment.
        """
        try:
            self._validate_state()
        except (TypeError, ValueError, RuntimeError):
            return False
        return True

    @property
    def is_configured(self) -> bool:
        """Alias for :attr:`configured`. ``True`` after :meth:`configure` succeeds."""
        return self.configured

    @property
    def is_vision_ready(self) -> bool:
        """``True`` when DNN features have been extracted and :attr:`vision` is safe to access."""
        return self._vision_data is not None and self._vision_data.has_visual_representations

    @property
    def n_trials(self) -> int:
        """Number of trials (patterns have rows rather than trials)."""
        if self.data_mode == "patterns":
            return 0
        if self.trial_starts is None:
            return 0
        return len(self.trial_starts)

    def _pattern_stim_ids(self) -> np.ndarray | None:
        """Return explicit row stimulus IDs, if pattern metadata provides them."""
        if self.data_mode != "patterns" or self.trial_meta is None:
            return None
        columns = getattr(self.trial_meta, "columns", ())
        if "stim_index" not in columns:
            return None
        stim_ids = np.asarray(self.trial_meta["stim_index"])
        n_rows = self._neuro_shape_dim(0)
        if stim_ids.ndim != 1 or len(stim_ids) != n_rows:
            return None
        return stim_ids

    def _stim_id_at_trial(self, i: int) -> Any:
        """Return the stimulus ID presented at trial *i*.

        Parameters
        ----------
        i : int
            Trial index (zero-based).

        Returns
        -------
        Any
            Element from ``_stim_labels`` at the vision onset of trial *i*.
            For ``data_mode="epochs"`` the labels array is 2-D and indexed as
            ``[i, onset]``; for continuous/patterns it is 1-D and indexed as
            ``[onset]``.
        """
        onset = int(self.vision_onsets[i])  # ty: ignore[not-subscriptable]
        if self.data_mode == "epochs":
            return self._stim_labels[i, onset]  # ty: ignore[not-subscriptable]
        return self._stim_labels[onset]  # ty: ignore[not-subscriptable]

    @property
    def trial_stim_ids(self) -> np.ndarray:
        """Stimulus IDs aligned to trial or pattern rows.

        Pattern data exposes IDs only when row metadata explicitly contains a
        ``stim_index`` column.  Row position alone never implies stimulus
        identity.

        Raises
        ------
        RuntimeError
            If the active mode is incomplete, or patterns have no explicit row
            stimulus IDs.
        """
        if not self.configured:
            raise RuntimeError("BaseData is incomplete for its data_mode.")
        if self.data_mode == "patterns":
            stim_ids = self._pattern_stim_ids()
            if stim_ids is None:
                raise RuntimeError(
                    "Pattern rows have no explicit stimulus IDs. "
                    "Provide trial_meta with a 'stim_index' column for vision alignment."
                )
            return stim_ids.copy()
        if self._trial_stim_ids is not None:
            return self._trial_stim_ids.copy()
        values = [self._stim_id_at_trial(i) for i in range(self.n_trials)]
        labels = self._stim_labels
        if labels is not None and labels.dtype != object and self.vision_info is not None:
            known_ids = self.vision_info.get("stim_ids", [])
            lookup = {_scalar_identity(known): known for known in known_ids}
            values = [lookup.get(_scalar_identity(value), value) for value in values]
        return _coerce_scalar_array(values)

    @property
    def stim_labels(self) -> np.ndarray | None:
        """Raw stimulus label array from the trial layout (materialized lazily).

        Shape depends on ``data_mode``:

        - ``"continuous"`` → ``(ntime,)``
        - ``"epochs"`` → ``(n_trials, n_timebins)``

        ``None`` before :meth:`configure` is called.
        """
        if (
            self._stim_labels is None
            and self._trial_stim_ids is not None
            and self.vision_onsets is not None
            and self.data_mode in ("continuous", "epochs")
        ):
            if self.data_mode == "continuous":
                ntime = self._neuro_shape_dim(0)
                if ntime > 0:
                    self._stim_labels = _stim_labels_continuous(ntime, self.vision_onsets, self._trial_stim_ids)
            else:
                n_trials = len(self._trial_stim_ids)
                n_timebins = self._neuro_shape_dim(1)
                if n_timebins > 0:
                    self._stim_labels = _stim_labels_epochs(
                        n_trials, n_timebins, self.vision_onsets, self._trial_stim_ids
                    )
        return self._stim_labels

    @stim_labels.setter
    def stim_labels(self, value: np.ndarray | None) -> None:
        self._stim_labels = value

    @property
    def trial(self) -> np.ndarray | None:
        """Trial-ID array from the trial layout (materialized lazily).

        Shape depends on ``data_mode``:

        - ``"continuous"`` → ``(ntime,)``
        - ``"epochs"`` → ``(n_trials, n_timebins)``

        Raises ``ValueError`` if requested on overlapping continuous trials.
        ``None`` before :meth:`configure` is called.
        """
        if (
            self._trial is None
            and self.trial_starts is not None
            and self.trial_ends is not None
            and self.data_mode in ("continuous", "epochs")
        ):
            if self.data_mode == "continuous":
                ntime = self._neuro_shape_dim(0)
                if ntime > 0:
                    self._trial = _trial_array_continuous(ntime, self.trial_starts, self.trial_ends)
            else:
                n_trials = len(self.trial_starts)
                n_timebins = self._neuro_shape_dim(1)
                if n_timebins > 0:
                    self._trial = _trial_array_epochs(n_trials, n_timebins)
        return self._trial

    @trial.setter
    def trial(self, value: np.ndarray | None) -> None:
        self._trial = value

    def _restore_vision_data(self, store: Any) -> None:
        """Controlled write point for reconstructed VisionData (used by h5_persistence).

        Parameters
        ----------
        store : VisionData or None
            Reconstructed :class:`~vneurotk.vision.data.VisionData` instance,
            or ``None`` to clear.
        """
        self._vision_data = store

    @property
    def info(self) -> Info:
        """Summary of neuro, visual, and trial metadata."""
        return Info(
            neuro={
                "n_time": self.ntime,
                "n_chan": self.nchan,
                "sfreq": self.neuro_info.get("sfreq"),
                "highpass": self.neuro_info.get("highpass"),
                "lowpass": self.neuro_info.get("lowpass"),
            },
            visual=self.vision_info,
            trial=self.trial_info,
            configured=self.configured,
            data_mode=self.data_mode,
        )

    # ------------------------------------------------------------------
    # configure()
    # ------------------------------------------------------------------

    def configure(
        self,
        stim_ids: np.ndarray | list,
        trial_window: list[float | int] | None = None,
        vision_onsets: np.ndarray | None = None,
        vision_db: dict | list | np.ndarray | None = None,
        *,
        allow_overlap: bool = True,
        unit: Literal["auto", "seconds", "samples"] = "auto",
    ) -> None:
        """Attach stimulus and trial structure to the data.

        For continuous data (``data_mode == "continuous"``), both
        *trial_window* and *vision_onsets* are required.

        For pre-epoched data (``data_mode == "epochs"``), both parameters
        are optional: *vision_onsets* falls back to any already-stored value,
        then defaults to index 0 of each epoch; *trial_window* is ignored.

        Parameters
        ----------
        stim_ids : array-like, shape (n_onsets,)
            Stimulus ID for each onset / trial, must match *vision_onsets*
            length and order.
        trial_window : list of float | int or None
            Two-element ``[start, end]`` relative to each onset.
            With ``unit="auto"``, float → seconds and int → samples.
            Required for continuous data; ignored for epochs data.
        vision_onsets : np.ndarray or None
            1-D array of stimulus onset sample indices.
            Required for continuous data.
            For epochs data defaults to already-stored value or 0.
        vision_db : dict, list, np.ndarray, or None
            Stimulus image source.  Stored immediately as the Stimulus Set for
            this Recording.  It can also be supplied later to
            :meth:`~vneurotk.vision.data.VisionData.extract_from` via
            :attr:`vision`.  If a Stimulus Set is already attached, it is
            replaced and an ``info`` message is logged.
        allow_overlap : bool, default=True
            Allow overlapping continuous trial windows when ``True``.
        unit : {"auto", "seconds", "samples"}, default="auto"
            Unit interpretation for *trial_window*.
        """
        if self.configured:
            logger.warning("re-configuring already configured BaseData, overwriting trial structure")

        visual_ids = _coerce_scalar_array(stim_ids)

        if self.data_mode == "patterns":
            raise ValueError("configure() is not supported for data_mode='patterns'.")

        if self.data_mode == "epochs":
            raw_shape = self._neuro.shape if self._neuro is not None else self.neuro_info.get("shape")
            if raw_shape is None:
                raise RuntimeError(
                    "neuro data shape must be available before configuring epochs data. "
                    "Call .load() or set neuro_info['shape'] first."
                )
            ts = build_trial_structure_epochs(
                visual_ids,
                vision_onsets,
                tuple(int(dim) for dim in raw_shape),
                existing_vision_onsets=self.vision_onsets,
            )
        else:
            if trial_window is None or vision_onsets is None:
                raise ValueError("trial_window and vision_onsets are required for continuous data.")
            ts = build_trial_structure_continuous(
                visual_ids,
                trial_window,
                vision_onsets,
                self.ntime,
                self._sampling_frequency(),
                neuro_shape=self._neuro.shape if self._neuro is not None else tuple(self.neuro_info.get("shape", ())),
                allow_overlap=allow_overlap,
                unit=unit,
            )
        staged_db = StimulusSet(visual_ids, vision_db) if vision_db is not None else None
        self._validate_neuro_info()
        if self._vision_data is not None:
            self._vision_data._validate_output_order(visual_ids)
        self._apply_trial_structure(ts)
        if self._vision_data is not None:
            self._vision_data.output_order = visual_ids

        if staged_db is not None:
            if self.vision.db is not None:
                logger.info("configure: replacing existing Stimulus Set with newly provided one.")
            self.vision.attach_db(staged_db)

    def _apply_trial_structure(self, ts: TrialStructure) -> None:
        """Write all trial-structure fields from *ts* to self atomically."""
        self._trial_stim_ids = ts.trial_stim_ids
        self._stim_labels = ts.stim_labels
        self._trial = ts.trial
        self.trial_starts = ts.trial_starts
        self.trial_ends = ts.trial_ends
        self.vision_onsets = ts.vision_onsets
        self.vision_info = ts.vision_info
        self.trial_info = ts.trial_info

    # ------------------------------------------------------------------
    # Trial / channel selection and mode conversion
    # ------------------------------------------------------------------

    def select_trials(self, selection: Any) -> BaseData:
        """Return a new :class:`BaseData` containing only the selected trials or rows.

        Parameters
        ----------
        selection : 1-D bool mask, 1-D int indices, or slice
            Trials (for ``continuous`` / ``epochs``) or rows (for ``patterns``)
            to retain.
        """
        if self.data_mode == "patterns":
            n_rows = self._neuro_shape_dim(0)
            idx = self._normalize_selection_indices(selection, n_rows)
            if len(idx) == 0:
                raise ValueError("selection must select at least one row for patterns data.")
            new_neuro = self.neuro.data[idx].copy()
            new_info = dict(self.neuro_info)
            new_info["shape"] = new_neuro.shape
            new_meta = self._slice_trial_meta(self.trial_meta, idx)
            new_vision_info: dict[str, Any] | None = None
            new_stim_ids: np.ndarray | None = None
            if new_meta is not None and "stim_index" in getattr(new_meta, "columns", ()):
                new_stim_ids = _coerce_scalar_array(new_meta["stim_index"])
                new_vision_info = cast(dict[str, Any], _build_vision_info(new_stim_ids))
            bd = BaseData.for_patterns(
                neuro=new_neuro,
                neuro_info=new_info,
                trial_meta=new_meta,
                vision_info=new_vision_info,
            )
            if self._vision_data is not None and new_stim_ids is not None:
                bd._restore_vision_data(self._clone_vision_data(new_stim_ids))
            return bd

        if not self.configured:
            raise RuntimeError("BaseData must be configured before calling select_trials().")
        idx = self._normalize_selection_indices(selection, self.n_trials)
        stim_ids = self.trial_stim_ids[idx].copy()
        new_starts = np.asarray(self.trial_starts)[idx].copy()
        new_ends = np.asarray(self.trial_ends)[idx].copy()
        new_onsets = np.asarray(self.vision_onsets)[idx].copy()
        new_meta = self._slice_trial_meta(self.trial_meta, idx)
        new_vision_info = cast(dict[str, Any], _build_vision_info(stim_ids))
        new_trial_info = cast(dict[str, Any] | None, self._subset_trial_info(self.trial_info, idx))
        new_info = dict(self.neuro_info)

        if self.data_mode == "epochs":
            if len(idx) == 0:
                raise ValueError("selection must select at least one trial for epochs data.")
            new_neuro = self.neuro.data[idx].copy()
            new_info["shape"] = new_neuro.shape
            bd = BaseData.for_epochs(
                neuro=new_neuro,
                neuro_info=new_info,
                trial_starts=new_starts,
                trial_ends=new_ends,
                vision_onsets=new_onsets,
                vision_info=new_vision_info,
                trial_info=new_trial_info,
                trial_meta=new_meta,
                trial_stim_ids=stim_ids,
            )
        else:
            bd = BaseData.for_continuous(
                neuro=self._neuro,
                neuro_info=new_info,
                trial_starts=new_starts,
                trial_ends=new_ends,
                vision_onsets=new_onsets,
                vision_info=new_vision_info,
                trial_info=new_trial_info,
                trial_meta=new_meta,
                trial_stim_ids=stim_ids,
            )
            if self._neuro is None and self._neuro_loader is not None:
                bd.set_neuro_loader(self._neuro_loader)
        if self._vision_data is not None:
            bd._restore_vision_data(self._clone_vision_data(stim_ids))
        return bd

    def pick_channels(self, channels: Any) -> BaseData:
        """Return a new :class:`BaseData` with only the specified channels.

        Parameters
        ----------
        channels : sequence of str, 1-D int indices, 1-D bool mask, or slice
            Channel names (requires ``neuro_info['ch_names']``) or indices/mask.
        """
        n_chan = self.nchan
        if isinstance(channels, slice):
            idx = self._normalize_selection_indices(channels, n_chan)
        else:
            seq = list(channels)
            if seq and all(isinstance(c, str) for c in seq):
                ch_names = self.neuro_info.get("ch_names")
                if ch_names is None:
                    raise ValueError("neuro_info['ch_names'] is required to pick channels by name.")
                name_to_idx = {name: i for i, name in enumerate(ch_names)}
                missing = [c for c in seq if c not in name_to_idx]
                if missing:
                    raise ValueError(f"Unknown channel name(s): {missing}.")
                idx = np.array([name_to_idx[c] for c in seq], dtype=np.int64)
            else:
                idx = self._normalize_selection_indices(channels, n_chan)
        if len(idx) == 0:
            raise ValueError("channels selection must select at least one channel.")

        new_neuro = self.neuro.data[..., idx].copy()
        new_info = dict(self.neuro_info)
        new_info["shape"] = new_neuro.shape
        if new_info.get("ch_names") is not None:
            orig_ch = list(new_info["ch_names"])
            new_info["ch_names"] = [orig_ch[int(i)] for i in idx]

        new_meta = (
            self.trial_meta.copy()
            if self.trial_meta is not None and hasattr(self.trial_meta, "copy")
            else self.trial_meta
        )
        bd = BaseData(
            neuro=new_neuro,
            neuro_info=new_info,
            stim_labels=None if self._trial_stim_ids is not None else self._stim_labels,
            vision_info=dict(cast(dict[str, Any], self.vision_info)) if self.vision_info is not None else None,
            trial=None if self._trial_stim_ids is not None else self._trial,
            trial_info=dict(cast(dict[str, Any], self.trial_info)) if self.trial_info is not None else None,
            trial_starts=self.trial_starts.copy() if self.trial_starts is not None else None,
            trial_ends=self.trial_ends.copy() if self.trial_ends is not None else None,
            vision_onsets=self.vision_onsets.copy() if self.vision_onsets is not None else None,
            trial_meta=new_meta,
            data_mode=self.data_mode,
            trial_stim_ids=self._trial_stim_ids.copy() if self._trial_stim_ids is not None else None,
        )
        if self._vision_data is not None:
            bd._restore_vision_data(self._clone_vision_data(self._vision_data.output_order.copy()))
        return bd

    def to_epochs(self) -> BaseData:
        """Convert a configured ``continuous`` recording into ``epochs`` mode."""
        if self.data_mode == "patterns":
            raise ValueError("Cannot convert patterns data to epochs.")
        if not self.configured:
            raise ValueError("BaseData must be configured before calling to_epochs().")

        if self.data_mode == "epochs":
            new_neuro = self.neuro.data.copy()
            starts = np.asarray(self.trial_starts, dtype=np.int64).copy()
            ends = np.asarray(self.trial_ends, dtype=np.int64).copy()
            onsets = np.asarray(self.vision_onsets, dtype=np.int64).copy()
        else:
            new_neuro = self.neuro.epochs.copy()
            n_trials, n_timepoints = new_neuro.shape[0], new_neuro.shape[1]
            starts = np.zeros(n_trials, dtype=np.int64)
            ends = np.full(n_trials, n_timepoints, dtype=np.int64)
            onsets = np.asarray(self.vision_onsets, dtype=np.int64) - np.asarray(self.trial_starts, dtype=np.int64)
            if np.any(onsets < 0) or np.any(onsets >= n_timepoints):
                raise ValueError("Computed epoch vision_onsets fall outside epoch boundaries.")

        stim_ids = self.trial_stim_ids.copy()
        new_info = dict(self.neuro_info)
        new_info["shape"] = new_neuro.shape
        new_meta = (
            self.trial_meta.copy()
            if self.trial_meta is not None and hasattr(self.trial_meta, "copy")
            else self.trial_meta
        )
        new_vision_info = dict(self.vision_info) if self.vision_info is not None else dict(_build_vision_info(stim_ids))
        new_trial_info = dict(self.trial_info) if self.trial_info is not None else None
        bd = BaseData.for_epochs(
            neuro=new_neuro,
            neuro_info=new_info,
            trial_starts=starts,
            trial_ends=ends,
            vision_onsets=onsets,
            vision_info=new_vision_info,
            trial_info=new_trial_info,
            trial_meta=new_meta,
            trial_stim_ids=stim_ids,
        )
        if self._vision_data is not None:
            bd._restore_vision_data(self._clone_vision_data(stim_ids))
        return bd

    def to_patterns(
        self,
        window: tuple[float | int, float | int] | None = None,
        *,
        unit: Literal["auto", "seconds", "samples"] = "auto",
        reducer: Literal["mean", "median", "sum"] = "mean",
    ) -> BaseData:
        """Aggregate epoched (or continuous) trials over time into ``patterns`` mode.

        Parameters
        ----------
        window : tuple of (start, end) or None
            Window relative to stimulus onset. ``None`` aggregates the full epoch.
        unit : {"auto", "seconds", "samples"}, default="auto"
            Unit interpretation for *window*.
        reducer : {"mean", "median", "sum"}, default="mean"
            Aggregation function applied across the time axis.
        """
        reducers: dict[str, Callable[..., np.ndarray]] = {
            "mean": np.mean,
            "median": np.median,
            "sum": np.sum,
        }
        if reducer not in reducers:
            raise ValueError(f"Invalid reducer {reducer!r}; expected one of: {', '.join(reducers)}.")
        reduce_fn = reducers[reducer]

        if self.data_mode == "patterns":
            raise ValueError("Data is already in patterns mode.")
        epochs_bd = self if self.data_mode == "epochs" else self.to_epochs()
        if not epochs_bd.configured:
            raise ValueError("BaseData must be configured before calling to_patterns().")

        data = epochs_bd.neuro.data
        n_trials, n_time = data.shape[0], data.shape[1]
        onsets = np.asarray(epochs_bd.vision_onsets, dtype=np.int64)

        if window is None:
            patterns = reduce_fn(data, axis=1)
        else:
            from numbers import Integral

            needs_sfreq = unit == "seconds" or (unit == "auto" and any(not isinstance(v, Integral) for v in window))
            sfreq = float(epochs_bd._sampling_frequency()) if needs_sfreq else 1.0
            rel_start, rel_end = _window_to_samples(window, sfreq, unit=unit)
            if rel_start >= rel_end:
                raise ValueError("window start must be less than end after conversion.")
            if np.all(onsets == onsets[0]):
                s = int(onsets[0]) + rel_start
                e = int(onsets[0]) + rel_end
                if s < 0 or e > n_time or s >= e:
                    raise ValueError(f"window [{s}, {e}) is out of bounds for epoch length {n_time}.")
                patterns = reduce_fn(data[:, s:e, :], axis=1)
            else:
                rows = []
                for i in range(n_trials):
                    s = int(onsets[i]) + rel_start
                    e = int(onsets[i]) + rel_end
                    if s < 0 or e > n_time or s >= e:
                        raise ValueError(f"window [{s}, {e}) for trial {i} is out of bounds for epoch length {n_time}.")
                    rows.append(reduce_fn(data[i, s:e, :], axis=0))
                patterns = np.stack(rows)

        import pandas as pd

        stim_ids = epochs_bd.trial_stim_ids.copy()
        stim_col = pd.Series(stim_ids.tolist(), dtype=object) if stim_ids.dtype == object else stim_ids
        if isinstance(epochs_bd.trial_meta, pd.DataFrame):
            new_meta = epochs_bd.trial_meta.reset_index(drop=True).copy()
            new_meta["stim_index"] = stim_col
        else:
            new_meta = pd.DataFrame({"stim_index": stim_col})

        new_info = dict(epochs_bd.neuro_info)
        new_info["shape"] = patterns.shape
        new_vision_info = dict(_build_vision_info(stim_ids))
        bd = BaseData.for_patterns(
            neuro=patterns,
            neuro_info=new_info,
            trial_meta=new_meta,
            vision_info=new_vision_info,
        )
        if epochs_bd._vision_data is not None:
            bd._restore_vision_data(epochs_bd._clone_vision_data(stim_ids))
        return bd

    def average_by_stimulus(self) -> BaseData:
        """Average repeated trials or pattern rows sharing the same stimulus ID.

        Stimuli are ordered by first appearance, preserving typed IDs via
        :func:`~vneurotk.core.stimulus._scalar_identity`.
        """
        if self.data_mode == "continuous":
            return self.to_epochs().average_by_stimulus()

        import pandas as pd

        if self.data_mode == "patterns":
            stim_ids = self._pattern_stim_ids()
            if stim_ids is None:
                raise ValueError("average_by_stimulus() for patterns requires trial_meta['stim_index'].")
            data = self.neuro.data
            groups: dict[tuple[str, Any], tuple[Any, list[int]]] = {}
            for i, sid in enumerate(stim_ids):
                native = sid.item() if hasattr(sid, "item") else sid
                ident = _scalar_identity(native)
                if ident not in groups:
                    groups[ident] = (native, [])
                groups[ident][1].append(i)
            if not groups:
                raise ValueError("Cannot average an empty patterns recording.")
            unique_list = [orig for orig, _ in groups.values()]
            counts = [len(idxs) for _, idxs in groups.values()]
            unique_arr = _coerce_scalar_array(unique_list)
            averaged = np.stack([np.mean(data[idxs], axis=0) for _, idxs in groups.values()])
            stim_col = pd.Series(unique_list, dtype=object) if unique_arr.dtype == object else unique_arr
            new_meta = pd.DataFrame({"stim_index": stim_col, "n_repeats": counts})
            new_info = dict(self.neuro_info)
            new_info["shape"] = averaged.shape
            new_vision_info = dict(_build_vision_info(unique_arr))
            bd = BaseData.for_patterns(
                neuro=averaged,
                neuro_info=new_info,
                trial_meta=new_meta,
                vision_info=new_vision_info,
            )
            if self._vision_data is not None:
                bd._restore_vision_data(self._clone_vision_data(unique_arr))
            return bd

        if not self.configured:
            raise ValueError("BaseData must be configured before calling average_by_stimulus().")
        stim_ids = self.trial_stim_ids
        data = self.neuro.data
        groups = {}
        for i, sid in enumerate(stim_ids):
            native = sid.item() if hasattr(sid, "item") else sid
            ident = _scalar_identity(native)
            if ident not in groups:
                groups[ident] = (native, [])
            groups[ident][1].append(i)
        if not groups:
            raise ValueError("Cannot average an empty epochs recording.")
        unique_list = [orig for orig, _ in groups.values()]
        counts = [len(idxs) for _, idxs in groups.values()]
        unique_arr = _coerce_scalar_array(unique_list)
        averaged = np.stack([np.mean(data[idxs], axis=0) for _, idxs in groups.values()])
        stim_col = pd.Series(unique_list, dtype=object) if unique_arr.dtype == object else unique_arr
        new_meta = pd.DataFrame({"stim_index": stim_col, "n_repeats": counts})

        n_unique, n_time = averaged.shape[0], averaged.shape[1]
        starts = np.zeros(n_unique, dtype=np.int64)
        ends = np.full(n_unique, n_time, dtype=np.int64)
        orig_onsets = np.asarray(self.vision_onsets, dtype=np.int64)
        new_onsets = np.array([int(orig_onsets[idxs[0]]) for _, idxs in groups.values()], dtype=np.int64)
        if np.all(new_onsets == new_onsets[0]):
            onset = int(new_onsets[0])
            new_trial_info: dict[str, Any] = {"baseline": [-onset, 0], "trial_window": [-onset, n_time - onset]}
        else:
            new_trial_info = {
                "baseline": [[-int(onset), 0] for onset in new_onsets],
                "trial_window": [[-int(onset), n_time - int(onset)] for onset in new_onsets],
            }
        new_info = dict(self.neuro_info)
        new_info["shape"] = averaged.shape
        new_vision_info = dict(_build_vision_info(unique_arr))
        bd = BaseData.for_epochs(
            neuro=averaged,
            neuro_info=new_info,
            trial_starts=starts,
            trial_ends=ends,
            vision_onsets=new_onsets,
            vision_info=new_vision_info,
            trial_info=new_trial_info,
            trial_meta=new_meta,
            trial_stim_ids=unique_arr,
        )
        if self._vision_data is not None:
            bd._restore_vision_data(self._clone_vision_data(unique_arr))
        return bd

    # ------------------------------------------------------------------
    # Explicit load
    # ------------------------------------------------------------------

    def load(self) -> BaseData:
        """Explicitly load neuro data into memory and return self.

        Returns
        -------
        BaseData
            self, for method chaining.
        """
        if self._neuro is None and self._neuro_loader is not None:
            _ = self.neuro
        elif self._neuro is not None:
            logger.debug("neuro already loaded, skipping .load()")
        return self

    # ------------------------------------------------------------------
    # plot()
    # ------------------------------------------------------------------

    def plot(
        self,
        window: tuple[float | int, float | int] = (0.0, 5.0),
        figsize: tuple[float, float] = (6, 3),
        cmap_neuro: str = "Greys",
        cmap_ontime: str = "summer",
        color_offtime: str = "black",
        marker_size: float = 40,
        *,
        unit: Literal["auto", "seconds", "samples"] = "auto",
    ):
        """Plot neural activity alongside stimulus labels.

        Parameters
        ----------
        window : tuple of float | int
            Display window. With ``unit="auto"``, float values are seconds and
            int values are samples.
        figsize : tuple of float
            Figure size ``(width, height)``.
        cmap_neuro : str
            Colormap for neural heatmap.
        cmap_ontime : str
            Colormap for in-trial time.
        color_offtime : str
            Color for off-trial points.
        marker_size : float
            Scatter marker size.
        unit : {"auto", "seconds", "samples"}, default="auto"
            Unit interpretation for *window*.

        Returns
        -------
        matplotlib.figure.Figure

        Raises
        ------
        ValueError
            If ``data_mode="patterns"``, which has no time axis.
        """
        if self.data_mode == "patterns":
            raise ValueError("Pattern data has no time axis and cannot be plotted as a recording.")

        try:
            from vneurotk.viz.data import plot_data
        except ImportError as exc:
            if exc.name is not None and exc.name.startswith("matplotlib"):
                raise ImportError("Plotting requires matplotlib. Install it with: pip install 'vneurotk[viz]'") from exc
            raise

        neuro = self.neuro.data
        if self.trial_starts is not None and self.trial_ends is not None and self.vision_onsets is not None:
            stim_ids = self.trial_stim_ids
            if self.data_mode == "epochs":
                n_trials, n_time = neuro.shape[0], neuro.shape[1]
                neuro = neuro.reshape(-1, neuro.shape[-1])
                starts = np.arange(n_trials, dtype=np.int64) * n_time
                ends = starts + n_time
                onsets = starts + np.asarray(self.vision_onsets, dtype=np.int64)
            else:
                starts = np.asarray(self.trial_starts, dtype=np.int64)
                ends = np.asarray(self.trial_ends, dtype=np.int64)
                onsets = np.asarray(self.vision_onsets, dtype=np.int64)
            return plot_data(
                neuro=neuro,
                visual=None,
                sfreq=self._sampling_frequency(),
                trial=None,
                trial_window=None,
                trial_starts=starts,
                trial_ends=ends,
                vision_onsets=onsets,
                trial_stim_ids=stim_ids,
                figsize=figsize,
                window=window,
                unit=unit,
                cmap_neuro=cmap_neuro,
                cmap_ontime=cmap_ontime,
                color_offtime=color_offtime,
                marker_size=marker_size,
            )

        if self.data_mode == "epochs":
            neuro = neuro.reshape(-1, neuro.shape[-1])
        return plot_data(
            neuro=neuro,
            visual=None,
            sfreq=self._sampling_frequency(),
            trial=None,
            trial_window=None,
            figsize=figsize,
            window=window,
            unit=unit,
            cmap_neuro=cmap_neuro,
            cmap_ontime=cmap_ontime,
            color_offtime=color_offtime,
            marker_size=marker_size,
        )

    # ------------------------------------------------------------------
    # save()
    # ------------------------------------------------------------------

    def save(
        self,
        path: Any,
        *,
        compression: str | None = "gzip",
        compression_opts: Any = 4,
        chunk_target_bytes: int = 1024 * 1024,
    ) -> None:
        """Persist data that is complete for its active mode to an HDF5 file.

        Parameters
        ----------
        path : VTKPath | pathlib.Path | str
            Destination file path.
        compression : str or None
            HDF5 filter for neural and activation arrays. Defaults to ``"gzip"``;
            pass ``None`` to disable compression.
        compression_opts : Any
            Filter-specific options; defaults to gzip level 4.
        chunk_target_bytes : int
            Approximate maximum chunk size for large numerical arrays. Defaults
            to 1 MiB and preserves lazy dataset loading.

        Raises
        ------
        RuntimeError
            If the data is incomplete for its active mode.
        """
        self._validate_state()

        from vneurotk.io.h5_persistence import save_recording

        save_recording(
            self,
            self._resolve_path(path),
            compression=compression,
            compression_opts=compression_opts,
            chunk_target_bytes=chunk_target_bytes,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _sampling_frequency(self) -> float | int:
        """Return the sampling-frequency value for downstream validation."""
        sfreq = self.neuro_info.get("sfreq")
        if sfreq is None:
            raise ValueError("neuro_info['sfreq'] is required for this operation.")
        return sfreq

    def _clone_vision_data(self, output_order: np.ndarray) -> Any:
        """Create a fresh VisionData sharing records and db with *output_order*."""
        if self._vision_data is None:
            return None
        from vneurotk.vision.data import VisionData

        vd = VisionData(output_order, vision_db=self._vision_data.db)
        vd._records = dict(self._vision_data._records)
        vd._validate_output_order(np.asarray(output_order))
        return vd

    @staticmethod
    def _normalize_selection_indices(selection: Any, n_items: int) -> np.ndarray:
        """Normalize a slice, 1-D boolean mask, or 1-D integer index array."""
        if isinstance(selection, slice):
            return np.arange(n_items, dtype=np.int64)[selection]
        arr = np.asarray(selection)
        if arr.ndim != 1:
            raise ValueError(f"selection must be a 1-D mask, 1-D integer indices, or slice; got shape {arr.shape}.")
        if arr.dtype == bool:
            if len(arr) != n_items:
                raise ValueError(f"Boolean mask length {len(arr)} must match item count {n_items}.")
            return np.flatnonzero(arr)
        if len(arr) == 0:
            return np.empty(0, dtype=np.int64)
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"selection must contain booleans or integers, got dtype {arr.dtype}.")
        indices = arr.astype(np.int64, copy=False)
        if np.any(indices < -n_items) or np.any(indices >= n_items):
            raise IndexError(f"selection index out of bounds for length {n_items}.")
        return np.where(indices < 0, indices + n_items, indices)

    @staticmethod
    def _slice_trial_meta(trial_meta: Any, indices: np.ndarray) -> Any:
        """Slice a DataFrame or array-like trial_meta along axis 0."""
        if trial_meta is None:
            return None
        if hasattr(trial_meta, "iloc"):
            return trial_meta.iloc[indices].reset_index(drop=True)
        return np.asarray(trial_meta)[indices]

    @staticmethod
    def _subset_trial_info(trial_info: TrialInfo | None, indices: np.ndarray) -> TrialInfo | None:
        """Subset per-trial window entries in trial_info while keeping shared windows."""
        if trial_info is None:
            return None
        new_info: dict[str, Any] = dict(cast(dict[str, Any], trial_info))
        for key in ("baseline", "trial_window"):
            if key not in new_info or new_info[key] is None:
                continue
            val = new_info[key]
            arr = np.asarray(val)
            if arr.ndim == 2:
                new_info[key] = [list(val[int(i)]) for i in indices]
        return cast(TrialInfo, new_info)

    def _validate_neuro_info(self) -> tuple[int, ...]:
        """Validate neural shape and channel metadata consistency."""
        raw_shape = self._neuro.shape if self._neuro is not None else self.neuro_info.get("shape")
        if raw_shape is None:
            raise RuntimeError("Cannot save incomplete BaseData state: neural shape is unavailable.")
        try:
            shape = tuple(int(dim) for dim in raw_shape)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid neural shape {raw_shape!r}.") from exc
        if self._neuro is not None and self.neuro_info.get("shape") is not None:
            declared = tuple(int(dim) for dim in self.neuro_info["shape"])
            if declared != shape:
                raise ValueError(f"neuro_info['shape'] {declared!r} contradicts actual neural data shape {shape!r}.")
        if len(shape) == 0 or any(dim <= 0 for dim in shape):
            raise ValueError(f"Neural data must have positive dimensions, got shape {shape!r}.")
        ch_names = self.neuro_info.get("ch_names")
        if ch_names is not None and len(ch_names) != shape[-1]:
            raise ValueError(
                f"neuro_info['ch_names'] length must match channel count {shape[-1]}, got {len(ch_names)}."
            )
        return shape

    def _validate_state(self) -> None:
        """Raise when mutable state violates the active data-mode contract."""
        shape = self._validate_neuro_info()

        if self.data_mode == "patterns":
            if len(shape) != 2:
                raise ValueError(f"patterns neuro data must be 2-D, got shape {shape}.")
            if self.trial_meta is not None and len(self.trial_meta) != shape[0]:
                raise ValueError(
                    f"trial_meta length must match pattern row count {shape[0]}, got {len(self.trial_meta)}."
                )
            return

        fields = {
            "trial_starts": self.trial_starts,
            "trial_ends": self.trial_ends,
            "vision_onsets": self.vision_onsets,
            "vision_info": self.vision_info,
            "trial_info": self.trial_info,
        }
        missing = [name for name, value in fields.items() if value is None]
        if self._trial_stim_ids is None and (self._stim_labels is None or self._trial is None):
            if self._stim_labels is None and self._trial is None:
                missing.append("trial_stim_ids (or stim_labels and trial)")
            elif self._stim_labels is None:
                missing.append("stim_labels")
            else:
                missing.append("trial")
        if missing:
            raise RuntimeError(
                "Cannot save incomplete BaseData state; call configure() to provide missing required field(s): "
                + ", ".join(missing)
                + "."
            )
        validate_trial_structure_state(
            data_mode=self.data_mode,
            neuro_shape=shape,
            trial_stim_ids=self._trial_stim_ids,
            stim_labels=self._stim_labels,
            trial=self._trial,
            trial_starts=cast(np.ndarray, self.trial_starts),
            trial_ends=cast(np.ndarray, self.trial_ends),
            vision_onsets=cast(np.ndarray, self.vision_onsets),
            vision_info=cast(VisionInfo, self.vision_info),
            trial_info=cast(TrialInfo, self.trial_info),
            trial_meta=self.trial_meta,
        )

    @staticmethod
    def _infer_data_mode(neuro: np.ndarray | None, explicit: DataMode | None) -> DataMode:
        if explicit is not None:
            if explicit not in _VALID_DATA_MODES:
                choices = ", ".join(sorted(_VALID_DATA_MODES))
                raise ValueError(f"Invalid data_mode {explicit!r}; expected one of: {choices}.")
            return explicit
        if neuro is not None and neuro.ndim == 3:
            return "epochs"
        return "continuous"

    @staticmethod
    def _resolve_path(path: Any) -> Path:
        if hasattr(path, "fpath"):
            return Path(path.fpath)
        return Path(path)

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        parts = [
            f"BaseData(ntime={self.ntime}, nchan={self.nchan}",
            f"n_trials={self.n_trials}, configured={self.configured}",
            f"data_mode='{self.data_mode}'",
        ]
        if self.has_vision:
            parts.append("has_vision=True")
        if self._neuro is None and self._neuro_loader is not None:
            parts.append("neuro=<lazy>")
        return ", ".join(parts) + ")"

    def _repr_html_(self) -> str:
        return self.info._repr_html_()
