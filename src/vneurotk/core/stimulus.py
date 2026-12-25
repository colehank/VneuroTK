"""Stimulus Set — image database for a Joint Data Object."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

StimImage = Any  # PIL.Image | np.ndarray | Path | str


def _norm_key(sid: Any) -> Any:
    """Convert numpy scalars to Python natives for dict keys."""
    return sid.item() if hasattr(sid, "item") else sid


def _scalar_identity(value: Any) -> tuple[str, Any]:
    """Return a hashable key that keeps bool, numeric, and str IDs distinct."""
    native = _norm_key(value)
    if isinstance(native, bool):
        return ("bool", native)
    if isinstance(native, (int, float)):
        return ("number", native)
    if isinstance(native, str):
        return ("str", native)
    return (type(native).__qualname__, native)


def _coerce_scalar_array(values: Any, *, copy: bool = False) -> np.ndarray:
    """Coerce scalar values without erasing heterogeneous Python types.

    Homogeneous inputs retain NumPy's compact native dtype. Sequence inputs
    containing different scalar types use object dtype so identities such as
    ``True`` versus ``2`` and ``1`` versus ``"1"`` survive coercion.
    """
    if isinstance(values, np.ndarray):
        return values.copy() if copy else values

    object_array = np.asarray(values, dtype=object)
    scalar_types = {type(_norm_key(value)) for value in object_array.ravel()}
    if len(scalar_types) > 1:
        return object_array.copy() if copy else object_array

    compact_array = np.asarray(object_array.tolist())
    result = compact_array if compact_array.dtype.kind != "O" else object_array
    return result.copy() if copy else result


def _unique_ordered_keys(stim_ids: Any) -> list[Any]:
    """Return unique values from *stim_ids* in first-appearance order."""
    seen: set[tuple[str, Any]] = set()
    result: list[Any] = []
    for sid in stim_ids:
        key = _norm_key(sid)
        identity = _scalar_identity(key)
        if identity not in seen:
            seen.add(identity)
            result.append(key)
    return result


def _sort_unique_ids(unique_ids: list[Any]) -> list[Any]:
    """Sort *unique_ids* only when all entries share one comparable type."""
    if len({type(value) for value in unique_ids}) > 1:
        return unique_ids
    try:
        return sorted(unique_ids)
    except TypeError:
        return unique_ids


class _TypedKeyMapping(Mapping[Any, Any]):
    """Read-only mapping that keeps bool, numeric, and str keys distinct."""

    def __init__(self, entries: list[tuple[Any, Any]] | Mapping[Any, Any]) -> None:
        pairs = entries.items() if isinstance(entries, Mapping) else entries
        self._data: dict[tuple[str, Any], tuple[Any, Any]] = {}
        for key, value in pairs:
            native = _norm_key(key)
            self._data[_scalar_identity(native)] = (native, value)

    def __getitem__(self, key: Any) -> Any:
        return self._data[_scalar_identity(key)][1]

    def __iter__(self) -> Iterator[Any]:
        for orig_key, _ in self._data.values():
            yield orig_key

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: object) -> bool:
        return _scalar_identity(key) in self._data

    def __repr__(self) -> str:
        body = ", ".join(f"{k!r}: {v!r}" for k, v in self._data.values())
        return f"{{{body}}}"


class StimulusSet:
    """Container linking per-onset stimulus IDs to per-stimulus images.

    Parameters
    ----------
    stim_ids : array-like, shape (n_onsets,)
        Stimulus ID for each onset.
    stimuli : dict, list, np.ndarray, or None
        Image source for each unique stimulus.

        ``dict``
            ``{stim_id: image}`` — explicit mapping.
        ``list`` / ``np.ndarray`` of length *n_unique*
            Auto-assigned in first-appearance order from *stim_ids*.
        ``list`` / ``np.ndarray`` of length *n_onsets*
            Aggregated per stim_id (first occurrence wins per id).
        ``None``
            Only stim IDs are stored; no image data.

    Notes
    -----
    Supported image types: ``PIL.Image``, ``np.ndarray``, ``Path``, ``str``.
    ``Path`` / ``str`` entries are **lazily loaded** as ``PIL.Image`` on
    ``__getitem__`` access.

    Examples
    --------
    >>> ss = StimulusSet(stim_ids=[0, 1, 0], stimuli={0: arr0, 1: arr1})
    >>> ss[0]   # returns arr0
    """

    def __init__(
        self,
        stim_ids: np.ndarray | list,
        stimuli: Mapping[Any, StimImage] | list | np.ndarray | None = None,
    ) -> None:
        self._vision_id = _coerce_scalar_array(stim_ids, copy=True)
        if self._vision_id.ndim != 1:
            raise ValueError(f"stim_ids must be 1-D, got shape {self._vision_id.shape}")

        self._stimuli: Mapping[Any, StimImage] | None = None
        if stimuli is not None:
            self._stimuli = self._build_stimuli(self._vision_id, stimuli)

    # --- properties -------------------------------------------------------

    @property
    def stim_ids(self) -> np.ndarray:
        """Per-onset stimulus IDs, shape ``(n_onsets,)``."""
        return self._vision_id

    @property
    def stimuli(self) -> Mapping[Any, StimImage] | None:
        """Dict ``{stim_id: image}`` or ``None`` if not provided."""
        return self._stimuli

    @property
    def unique_ids(self) -> list:
        """Unique stimulus IDs in sorted order when all entries share one comparable type."""
        return _sort_unique_ids(_unique_ordered_keys(self._vision_id))

    # --- item access ------------------------------------------------------

    def __getitem__(self, stim_id: Any) -> StimImage:
        """Return the image for *stim_id*, lazily loading Path / str entries."""
        if self._stimuli is None:
            raise KeyError("StimulusSet has no stimuli data (vision_db=None)")
        key = _norm_key(stim_id)
        img = self._stimuli[key]
        if isinstance(img, (str, Path)):
            try:
                from PIL import Image  # type: ignore[import]
            except ImportError as exc:
                raise ImportError(
                    "Pillow is required to load images from paths. Install with: pip install Pillow"
                ) from exc
            with Image.open(img) as opened:
                opened.load()
                return opened.copy()
        return img

    def __len__(self) -> int:
        return len(self._vision_id)

    def __contains__(self, stim_id: Any) -> bool:
        """Return True if *stim_id* has an associated image in this StimulusSet."""
        if self._stimuli is None:
            return False
        return _norm_key(stim_id) in self._stimuli

    def items(self):
        """Yield ``(stim_id, image)`` pairs for all unique stimuli."""
        if self._stimuli is None:
            return iter([])
        return iter(self._stimuli.items())

    def __repr__(self) -> str:
        has_db = self._stimuli is not None
        return f"StimulusSet(n_onsets={len(self._vision_id)}, n_unique={len(self.unique_ids)}, has_stimuli={has_db})"

    # --- explicit classmethods -------------------------------------------

    @classmethod
    def from_dict(cls, stim_ids: np.ndarray, stimuli: Mapping[Any, StimImage]) -> StimulusSet:
        """Build from an explicit ``{stim_id: image}`` mapping.

        Parameters
        ----------
        stim_ids : array-like, shape (n_onsets,)
            Stimulus ID per onset.
        stimuli : dict
            Complete ``{stim_id: image}`` mapping; every unique ID in
            *stim_ids* must have a corresponding entry. Mapping entries whose
            keys do not occur in *stim_ids* are ignored.

        Returns
        -------
        StimulusSet

        Raises
        ------
        ValueError
            If any unique stimulus ID has no mapping entry.
        """
        ss: StimulusSet = cls.__new__(cls)
        ss._vision_id = _coerce_scalar_array(stim_ids, copy=True)
        if ss._vision_id.ndim != 1:
            raise ValueError(f"stim_ids must be 1-D, got shape {ss._vision_id.shape}")

        ss._stimuli = StimulusSet._build_from_dict(ss._vision_id, stimuli)
        return ss

    @classmethod
    def from_unique_list(cls, stim_ids: np.ndarray, images: list) -> StimulusSet:
        """Build from a list of images aligned with unique stim_ids.

        *images* must have exactly as many entries as there are unique
        stimulus IDs, ordered by first appearance in *stim_ids*.

        Parameters
        ----------
        stim_ids : array-like, shape (n_onsets,)
            Stimulus ID per onset.
        images : list
            One image per unique stimulus, in first-appearance order.

        Returns
        -------
        StimulusSet

        Raises
        ------
        ValueError
            If ``len(images)`` does not equal the number of unique stim IDs.
        """
        ids = _coerce_scalar_array(stim_ids)
        unique_ordered = _unique_ordered_keys(ids)
        if len(unique_ordered) != len(images):
            raise ValueError(f"images length {len(images)} != {len(unique_ordered)} unique stim IDs")
        return cls.from_dict(ids, _TypedKeyMapping(list(zip(unique_ordered, images, strict=True))))

    @classmethod
    def from_h5(cls, stim_ids: np.ndarray, lazy_dict: Any) -> StimulusSet:
        """Build from a :class:`LazyH5Dict` or any Mapping for lazy HDF5 access.

        Parameters
        ----------
        stim_ids : array-like, shape (n_onsets,)
            Stimulus ID per onset.
        lazy_dict : Mapping
            Any mapping conforming to :class:`~vneurotk.vision.image_source.ImageSource`
            (e.g. :class:`~vneurotk.io.loader.LazyH5Dict`).

        Returns
        -------
        StimulusSet
        """
        ss: StimulusSet = cls.__new__(cls)
        ss._vision_id = _coerce_scalar_array(stim_ids, copy=True)
        if ss._vision_id.ndim != 1:
            raise ValueError(f"stim_ids must be 1-D, got shape {ss._vision_id.shape}")
        ss._stimuli = lazy_dict
        return ss

    # --- private helpers --------------------------------------------------

    @staticmethod
    def _infer_stimuli_mode(n_seq: int, n_unique: int, n_onsets: int) -> str:
        """Infer whether a sequence maps images by unique ID or by onset.

        Parameters
        ----------
        n_seq : int
            Length of the provided image sequence.
        n_unique : int
            Number of unique stimulus IDs.
        n_onsets : int
            Total number of onsets (trials).

        Returns
        -------
        str
            ``"by_unique"`` if *n_seq* == *n_unique*;
            ``"by_onset"`` if *n_seq* == *n_onsets* and *n_seq* != *n_unique*.

        Raises
        ------
        ValueError
            If *n_seq* matches neither *n_unique* nor *n_onsets*.
        """
        if n_seq == n_unique:
            return "by_unique"
        if n_seq == n_onsets:
            return "by_onset"
        raise ValueError(
            f"vision_db length {n_seq} does not match "
            f"n_unique={n_unique} or n_onsets={n_onsets}.  "
            "Provide a dict, or a list/array of length n_unique or n_onsets."
        )

    @staticmethod
    def _build_from_dict(stim_ids: np.ndarray, stimuli: Mapping[Any, Any]) -> _TypedKeyMapping:
        """Validate completeness, drop extra entries, and preserve typed keys."""
        indexed: dict[tuple[str, Any], tuple[Any, Any]] = {}
        for k, v in stimuli.items():
            native = _norm_key(k)
            indexed[_scalar_identity(native)] = (native, v)
        unique_ids = _unique_ordered_keys(stim_ids)
        missing = [stim_id for stim_id in unique_ids if _scalar_identity(stim_id) not in indexed]
        if missing:
            raise ValueError(f"stimuli mapping is missing {len(missing)} unique stimulus ID(s): {missing}")
        return _TypedKeyMapping([(stim_id, indexed[_scalar_identity(stim_id)][1]) for stim_id in unique_ids])

    @staticmethod
    def _build_stimuli(
        stim_ids: np.ndarray,
        stimuli: Mapping[Any, Any] | list | np.ndarray,
    ) -> Mapping[Any, Any]:
        if isinstance(stimuli, Mapping):
            if isinstance(stimuli, dict):
                return StimulusSet._build_from_dict(stim_ids, stimuli)
            return stimuli  # LazyH5Dict or other Mapping — preserve for lazy access

        seq: list = stimuli if isinstance(stimuli, list) else list(stimuli)
        n_onsets = len(stim_ids)
        unique_ordered = _unique_ordered_keys(stim_ids)
        n_unique = len(unique_ordered)

        mode = StimulusSet._infer_stimuli_mode(len(seq), n_unique, n_onsets)
        if mode == "by_unique":
            logger.debug("StimulusSet: auto-assigning {} images by unique-id order", n_unique)
            return _TypedKeyMapping(list(zip(unique_ordered, seq, strict=True)))
        else:
            logger.debug(
                "StimulusSet: aggregating {} onset images into {} unique ids",
                n_onsets,
                n_unique,
            )
            seen: set[tuple[str, Any]] = set()
            entries: list[tuple[Any, StimImage]] = []
            for sid, img in zip(stim_ids, seq, strict=True):
                key = _norm_key(sid)
                identity = _scalar_identity(key)
                if identity not in seen:
                    seen.add(identity)
                    entries.append((key, img))
            return _TypedKeyMapping(entries)
