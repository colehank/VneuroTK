"""Path class for ephys session-level data sources."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from vneurotk.io._base import BasePath

if TYPE_CHECKING:
    from vneurotk.core.recording import BaseData

EPHYS_DTYPES: frozenset[str] = frozenset(
    [
        "TrialRaster",
        "TrialRecord",
        "UnitProp",
        "MeanFr",
        "AvgPsth",
        "ChTrialRaster",
        "ChTrialRecord",
        "ChMeanFr",
        "ChProp",
        "ChStimFr",
    ]
)

EPHYS_EXTENSIONS: frozenset[str] = frozenset(["h5", "csv", "nwb"])


@dataclass
class EphysPath(BasePath):
    """Path class for ephys session-level data.

    Follows the naming convention::

        {root}/sessions/{session_id}/{dtype}_{session_id}[_probe{N}].{ext}

    The ``fpath`` property points to a file under ``sessions/``.
    Auxiliary properties ``raw_dir`` and ``nwb_path`` expose the ``raw/``
    and ``nwb/`` subdirectories for convenience.

    Parameters
    ----------
    root : Path
        Root project directory (e.g. ``DB/ephys/MonkeyVision``).
    session_id : str, optional
        Full session identifier, e.g. ``"251024_FanFan_nsd1w_MSB"``.
        Format: ``{date}_{subject}_{paradigm}_{region}``.
    dtype : str, optional
        Data type.  Must be one of :data:`EPHYS_DTYPES`.
    probe : int, optional
        Probe index (0-based).  ``None`` for single-probe sessions.
    extension : str, optional
        File extension.  Must be one of :data:`EPHYS_EXTENSIONS`.
        Default is ``"h5"``.
    """

    session_id: str | None = None
    dtype: str | None = None
    probe: int | None = None
    extension: str | None = None
    modality: str = field(default="ephys", init=False)

    def __post_init__(self) -> None:
        """Validate dtype and extension."""
        super().__post_init__()
        if self.dtype is not None and self.dtype not in EPHYS_DTYPES:
            raise ValueError(f"Invalid dtype '{self.dtype}'. Must be one of {sorted(EPHYS_DTYPES)}")
        if self.extension is not None:
            ext = self.extension.lstrip(".")
            if ext not in EPHYS_EXTENSIONS:
                raise ValueError(f"Invalid extension '{ext}'. Must be one of {sorted(EPHYS_EXTENSIONS)}")

    # ------------------------------------------------------------------
    # Primary path: sessions/
    # ------------------------------------------------------------------

    @property
    def session_dir(self) -> Path:
        """Directory containing this session's analysis files.

        Returns
        -------
        Path
            ``{root}/sessions/{session_id}``

        Raises
        ------
        ValueError
            If ``session_id`` is not set.
        """
        if self.session_id is None:
            raise ValueError("session_id must be set to access session_dir")
        return self.root / "sessions" / self.session_id

    @property
    def fpath(self) -> Path:
        """Full path to the session-level analysis file.

        Returns
        -------
        Path
            ``{root}/sessions/{session_id}/{dtype}_{session_id}[_probe{N}].{ext}``

        Raises
        ------
        ValueError
            If ``session_id`` or ``dtype`` is not set.
        """
        if self.session_id is None:
            raise ValueError("session_id must be set to construct fpath")
        if self.dtype is None:
            raise ValueError("dtype must be set to construct fpath")
        probe_tag = f"_probe{self.probe}" if self.probe is not None else ""
        filename = f"{self.dtype}_{self.session_id}{probe_tag}"
        ext = (self.extension or "h5").lstrip(".")
        return self.session_dir / f"{filename}.{ext}"

    # ------------------------------------------------------------------
    # Auxiliary paths: raw/ and nwb/
    # ------------------------------------------------------------------

    @property
    def raw_dir(self) -> Path:
        """Raw data directory for this session.

        Returns
        -------
        Path
            ``{root}/raw/{session_id}``

        Raises
        ------
        ValueError
            If ``session_id`` is not set.
        """
        if self.session_id is None:
            raise ValueError("session_id must be set to access raw_dir")
        return self.root / "raw" / self.session_id

    @property
    def nwb_path(self) -> Path:
        """Path to the NWB intermediate file for this session.

        Returns
        -------
        Path
            ``{root}/nwb/{session_id}[_probe{N}].nwb``

        Raises
        ------
        ValueError
            If ``session_id`` is not set.
        """
        if self.session_id is None:
            raise ValueError("session_id must be set to access nwb_path")
        probe_tag = f"_probe{self.probe}" if self.probe is not None else ""
        return self.root / "nwb" / f"{self.session_id}{probe_tag}.nwb"

    # ------------------------------------------------------------------
    # Convenience constructor
    # ------------------------------------------------------------------

    @classmethod
    def from_components(
        cls,
        root: str | Path,
        date: str,
        subject: str,
        paradigm: str,
        region: str,
        dtype: str | None = None,
        probe: int | None = None,
        extension: str = "h5",
    ) -> EphysPath:
        """Build an EphysPath from individual session components.

        Parameters
        ----------
        root : str or Path
            Root project directory.
        date : str
            Session date, e.g. ``"251024"``.
        subject : str
            Subject name, e.g. ``"FanFan"``.
        paradigm : str
            Paradigm string including optional block/run marker,
            e.g. ``"nsd1w"`` (paradigm ``nsd``, block ``1w``).
        region : str
            Brain region, e.g. ``"MSB"``.
        dtype : str, optional
            Data type (see :data:`EPHYS_DTYPES`).
        probe : int, optional
            Probe index (0-based).
        extension : str
            File extension.  Default ``"h5"``.

        Returns
        -------
        EphysPath
        """
        session_id = f"{date}_{subject}_{paradigm}_{region}"
        return cls(
            root=Path(root),
            session_id=session_id,
            dtype=dtype,
            probe=probe,
            extension=extension,
        )

    def load(self, pre_load: bool = False) -> BaseData:
        """Load this Ephys session into a :class:`~vneurotk.core.recording.BaseData`.

        Parameters
        ----------
        pre_load : bool
            If ``True``, eagerly load neuro data into memory before returning.

        Returns
        -------
        BaseData
        """
        from vneurotk.io.loader import _load_from_ephys

        bd = _load_from_ephys(self)
        return bd.load() if pre_load else bd
