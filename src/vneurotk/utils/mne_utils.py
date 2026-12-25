"""MNE-Python interoperability helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from numpy.typing import NDArray

if TYPE_CHECKING:
    import mne  # type: ignore[import-untyped]


def get_event_samples(raw: mne.io.BaseRaw, event_name: str = "stim_on") -> NDArray:
    """Return sample indices for annotations matching *event_name*.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        MNE Raw object containing annotations.
    event_name : str, default="stim_on"
        Annotation description / event key to extract.

    Returns
    -------
    numpy.ndarray
        1-D array of integer sample indices where *event_name* occurs.

    Raises
    ------
    ImportError
        If ``mne`` is not installed.
    KeyError
        If *event_name* is not present in ``raw`` annotations.
    """
    try:
        import mne  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError("mne is required for get_event_samples(). Install with: pip install 'vneurotk[mne]'") from exc

    ev, evid = mne.events_from_annotations(raw)
    event_id = evid[event_name]
    event_ev = ev[ev[:, 2] == event_id]
    return event_ev[:, 0]
