"""vneurotk.io — Path classes and data reading for VneuroTK."""

from __future__ import annotations

from vneurotk.io.ephys import EPHYS_DTYPES, EPHYS_EXTENSIONS, EphysPath
from vneurotk.io.loader import LazyH5Dict, LazyNeuroLoader, read
from vneurotk.io.path import BasePath, BIDSPath, MNEPath, VTKPath

__all__ = [
    "BasePath",
    "VTKPath",
    "EphysPath",
    "MNEPath",
    "BIDSPath",
    "read",
    "LazyH5Dict",
    "LazyNeuroLoader",
    "EPHYS_DTYPES",
    "EPHYS_EXTENSIONS",
]
