"""Abstract base class for VneuroTK data-source paths."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vneurotk.core.recording import BaseData


@dataclass
class BasePath(ABC):
    """Abstract base path for all VneuroTK data sources."""

    root: Path

    def __post_init__(self) -> None:
        """Convert root to Path if needed."""
        if not isinstance(self.root, Path):
            self.root = Path(self.root)

    @property
    @abstractmethod
    def fpath(self) -> Path:
        """Construct the full path to the underlying data file."""

    @abstractmethod
    def load(self, pre_load: bool = False) -> BaseData:
        """Load data described by this path into a :class:`BaseData`."""
