"""Path classes for VneuroTK data sources."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from vneurotk.io._base import BasePath
from vneurotk.io.ephys import EPHYS_DTYPES, EPHYS_EXTENSIONS, EphysPath  # noqa: F401

if TYPE_CHECKING:
    from vneurotk.core.recording import BaseData


@dataclass
class VTKPath(BasePath):
    """Base path class for VneuroTK data sources.

    Attributes
    ----------
    root : Path
        Root directory for the data.
    session : str | None
        Session identifier.
    subject : str | None
        Subject identifier.
    task : str | None
        Task identifier.
    run : str | None
        Run identifier.
    desc : str | None
        Description identifier.
    probe : int | None
        Probe number (ephys only).
    suffix : str | None
        File suffix.
    extension : str | None
        File extension.
    modality : str | None
        Data modality (ephys, mne, bids).
    """

    root: Path
    session: str | None = None
    subject: str | None = None
    task: str | None = None
    run: str | None = None
    desc: str | None = None
    probe: int | None = None
    suffix: str | None = None
    extension: str | None = None
    modality: str | None = None

    @property
    def fpath(self) -> Path:
        """Construct full file path.

        Returns
        -------
        Path
            Full file path constructed from attributes.
        """
        # Build filename from non-None attributes
        parts = []
        if self.subject is not None:
            parts.append(f"sub-{self.subject}")
        if self.session is not None:
            parts.append(f"ses-{self.session}")
        if self.task is not None:
            parts.append(f"task-{self.task}")
        if self.run is not None:
            parts.append(f"run-{self.run}")
        if self.desc is not None:
            parts.append(f"desc-{self.desc}")
        if self.probe is not None:
            parts.append(f"probe-{self.probe}")
        if self.suffix is not None:
            parts.append(self.suffix)

        filename = "_".join(parts) if parts else "data"

        # Add extension
        ext = self.extension if self.extension else ".h5"
        if not ext.startswith("."):
            ext = f".{ext}"

        return self.root / f"{filename}{ext}"

    def load(self, pre_load: bool = False) -> BaseData:
        """Load data described by this path into a
        :class:`~vneurotk.core.recording.BaseData`.

        For base :class:`VTKPath` instances pointing to a saved ``.h5`` file,
        loads via the internal HDF5 reader.  Typed subclasses override this
        method with format-specific loading logic.

        Raises
        ------
        NotImplementedError
            If this path does not point to a ``.h5`` file and has no typed
            loading strategy (i.e., it is a plain :class:`VTKPath`).
        """
        fpath = self.fpath
        if fpath.suffix == ".h5":
            from vneurotk.io.loader import _load_from_h5

            bd = _load_from_h5(fpath)
            return bd.load() if pre_load else bd
        raise NotImplementedError(
            f"{type(self).__name__} does not implement load() for non-HDF5 paths. "
            "Use a typed subclass (EphysPath, MNEPath, BIDSPath)."
        )


@dataclass
class MNEPath(VTKPath):
    """Path class for MNE data.

    Inherits all attributes from VTKPath.
    Sets modality to 'mne' by default.
    Constructs MNE-style file paths.
    """

    modality: str = field(default="mne", init=False)

    @property
    def fpath(self) -> Path:
        """Construct MNE-style file path.

        Returns
        -------
        Path
            Full file path in MNE format:
            root/sub-{subject}_ses-{session}_task-{task}_run-{run}_{suffix}.{extension}
        """
        parts = []
        if self.subject is not None:
            parts.append(f"sub-{self.subject}")
        if self.session is not None:
            parts.append(f"ses-{self.session}")
        if self.task is not None:
            parts.append(f"task-{self.task}")
        if self.run is not None:
            parts.append(f"run-{self.run}")
        if self.desc is not None:
            parts.append(f"desc-{self.desc}")

        filename = "_".join(parts) if parts else "data"

        if self.suffix is not None:
            filename = f"{filename}_{self.suffix}"

        ext = self.extension if self.extension else ".fif"
        if not ext.startswith("."):
            ext = f".{ext}"

        return self.root / f"{filename}{ext}"

    def load(self, pre_load: bool = False) -> BaseData:
        """Load this MNE recording into a :class:`~vneurotk.core.recording.BaseData`.

        Parameters
        ----------
        pre_load : bool
            If ``True``, eagerly load neuro data into memory before returning.

        Returns
        -------
        BaseData
        """
        from vneurotk.io.loader import _load_from_mne

        bd = _load_from_mne(self)
        return bd.load() if pre_load else bd


@dataclass
class BIDSPath(VTKPath):
    """Path class for BIDS data.

    Inherits all attributes from VTKPath.
    Sets modality to 'bids' by default.
    Wraps mne_bids.BIDSPath internally.
    """

    modality: str = field(default="bids", init=False)
    _bids_path_cache: Any = field(default=None, init=False, repr=False)
    _bids_path_key: tuple[Any, ...] | None = field(default=None, init=False, repr=False)

    @property
    def fpath(self) -> Path:
        """Get BIDS file path.

        Returns
        -------
        Path
            Full BIDS file path.
        """
        bp = self.bids_path
        if bp is not None:
            return Path(bp.fpath)
        # Fallback to basic path construction
        return super().fpath

    @property
    def bids_path(self) -> Any:
        """Get underlying mne_bids.BIDSPath object, recomputed if fields changed.

        Returns
        -------
        mne_bids.BIDSPath or None
            The wrapped BIDS path object, or ``None`` if ``mne_bids`` is unavailable.
        """
        key = (
            self.root,
            self.subject,
            self.session,
            self.task,
            self.run,
            self.desc,
            self.suffix,
            self.extension,
        )
        if self._bids_path_key == key:
            return self._bids_path_cache
        try:
            from mne_bids import BIDSPath as MNEBIDSPath  # type: ignore
        except ImportError:
            logger.warning("mne_bids not available, BIDSPath functionality limited")
            self._bids_path_cache = None
            self._bids_path_key = key
            return None
        kwargs: dict[str, Any] = {
            "root": self.root,
            "subject": self.subject,
            "session": self.session,
            "task": self.task,
            "run": self.run,
            "suffix": self.suffix,
            "extension": self.extension,
        }
        if self.desc is not None:
            kwargs["description"] = self.desc
        self._bids_path_cache = MNEBIDSPath(**kwargs)
        self._bids_path_key = key
        return self._bids_path_cache

    def load(self, pre_load: bool = False) -> BaseData:
        """Load this BIDS recording into a :class:`~vneurotk.core.recording.BaseData`.

        Parameters
        ----------
        pre_load : bool
            If ``True``, eagerly load neuro data into memory before returning.

        Returns
        -------
        BaseData
        """
        from vneurotk.io.loader import _load_from_bids

        bd = _load_from_bids(self)
        return bd.load() if pre_load else bd
