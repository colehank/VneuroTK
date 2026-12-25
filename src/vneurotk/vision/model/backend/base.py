"""Abstract base class for vision model backends.

A backend encapsulates:
1. Loading a model from its native library.
2. Preprocessing images into the required input format.
3. Running the forward pass.
4. Enumerating available layers.
5. Managing forward hooks to capture intermediate activations.
"""

from __future__ import annotations

import contextlib
import re
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    from torch import Tensor  # type: ignore

from vneurotk.vision.meta import UNKNOWN, ExtractionProvenance, ModelInfo, ModuleInfo

__all__ = ["BaseBackend", "ModuleInfo"]


class BaseBackend(ABC):
    """Abstract base for all feature-extraction backends.

    Subclasses implement :meth:`load`, :meth:`preprocess`,
    :meth:`forward`, and :meth:`get_model_meta`.  Hook management and
    module enumeration are provided here and shared.

    Parameters
    ----------
    device : str or torch.device
        Device for inference (default ``"cpu"``).
    """

    def __init__(self, device: str | torch.device = "cpu") -> None:
        import torch  # type: ignore

        self.device = torch.device(device)
        self.model: nn.Module | None = None
        self._hooks: list[Any] = []
        self._activations: OrderedDict[str, Tensor] = OrderedDict()
        self._hook_transform: Callable[[str, Any], Any] | None = None
        self._pretrained: bool | str = UNKNOWN

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def load(self, model_name: str, pretrained: bool = True) -> None:
        """Load the model into memory.

        Parameters
        ----------
        model_name : str
            Library-specific model identifier.
        pretrained : bool
            Whether to load pretrained weights.
        """

    @abstractmethod
    def preprocess(self, image: Any) -> dict[str, Any]:
        """Convert a PIL Image or Tensor to the model's input format.

        Parameters
        ----------
        image : PIL.Image.Image or np.ndarray or Tensor
            Raw input image.

        Returns
        -------
        dict[str, Any]
            Keyword arguments ready for ``forward()``.
        """

    @abstractmethod
    def forward(self, inputs: dict[str, Any]) -> Any:
        """Run a forward pass and return the raw model output.

        Parameters
        ----------
        inputs : dict[str, Any]
            Preprocessed inputs from :meth:`preprocess`.

        Returns
        -------
        Any
            Raw model output (Tensor or HuggingFace ModelOutput).
        """

    def enumerate_modules(self) -> list[ModuleInfo]:
        """Return metadata for all named modules in :attr:`hookable_model`.

        Returns
        -------
        list[ModuleInfo]
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        result = []
        for name, module in self.hookable_model.named_modules():
            if not name:
                continue
            result.append(
                ModuleInfo(
                    name=name,
                    module_type=type(module).__name__,
                    depth=name.count(".") + 1,
                    n_params=sum(p.numel() for p in module.parameters()),
                    is_leaf=len(list(module.children())) == 0,
                    param_shapes={n: tuple(p.shape) for n, p in module.named_parameters(recurse=False)},
                )
            )
        return result

    @abstractmethod
    def get_model_meta(self) -> ModelInfo:
        """Return model-level metadata.

        Returns
        -------
        ModelInfo
        """

    def get_extraction_provenance(
        self,
        *,
        selector: str = UNKNOWN,
        stimulus_content_hash: str | None = None,
    ) -> ExtractionProvenance:
        """Build provenance exclusively from locally available state.

        Subclasses may override :meth:`get_model_revision`,
        :meth:`get_preprocessing_description`, and :meth:`dependency_names` to
        expose richer metadata. No implementation should query a remote model
        registry while constructing provenance.
        """
        model_meta = self.get_model_meta()
        return ExtractionProvenance(
            backend=model_meta.backend or UNKNOWN,
            model_id=model_meta.model_id or UNKNOWN,
            model_revision=self.get_model_revision(),
            pretrained=self._pretrained,
            preprocessing=self.get_preprocessing_description(),
            selector=selector,
            dependency_versions=self.get_dependency_versions(),
            dtype=self.get_model_dtype(),
            device=str(self.device) if self.device is not None else UNKNOWN,
            writer_version=self._package_version("vneurotk"),
            stimulus_content_hash=stimulus_content_hash,
        )

    def get_model_revision(self) -> str:
        """Return a locally available model revision, or ``"unknown"``."""
        if self.model is not None:
            config = getattr(self.model, "config", None)
            for owner in (config, self.model):
                for name in ("_commit_hash", "commit_hash", "revision"):
                    value = getattr(owner, name, None)
                    if value:
                        return str(value)
        return UNKNOWN

    def get_preprocessing_description(self) -> str:
        """Return a stable local description of the image preprocessing."""
        return UNKNOWN

    def dependency_names(self) -> tuple[str, ...]:
        """Return backend-specific distributions whose versions are relevant."""
        return ("torch",)

    def get_dependency_versions(self) -> dict[str, str]:
        """Return installed dependency versions without importing packages."""
        names = ("vneurotk", *self.dependency_names())
        return {name: self._package_version(name) for name in dict.fromkeys(names)}

    @staticmethod
    def _package_version(distribution: str) -> str:
        try:
            return version(distribution)
        except PackageNotFoundError:
            return UNKNOWN

    def get_model_dtype(self) -> str:
        """Return the first model parameter dtype, or ``"unknown"``."""
        if self.model is None:
            return UNKNOWN
        try:
            parameter = next(self.model.parameters())
        except (StopIteration, AttributeError):
            return UNKNOWN
        return str(parameter.dtype).removeprefix("torch.")

    # ------------------------------------------------------------------
    # Image loading (shared)
    # ------------------------------------------------------------------

    @staticmethod
    def _load_images(image: Any) -> list:
        """Convert any supported input to a list of PIL Images.

        Parameters
        ----------
        image : PIL.Image.Image, np.ndarray, str, Path, or list of these
            Single image or batch.  String / ``Path`` values are opened from
            disk.  ``np.ndarray`` values are converted via
            ``PIL.Image.fromarray``.  An existing ``PIL.Image`` is passed
            through unchanged.

        Returns
        -------
        list[PIL.Image.Image]
        """
        from pathlib import Path

        import numpy as np
        from PIL import Image as PILImage

        images = image if isinstance(image, list) else [image]
        result = []
        for img in images:
            if isinstance(img, (str, Path)):
                with PILImage.open(img) as opened:
                    result.append(opened.convert("RGB"))
                continue
            if isinstance(img, np.ndarray):
                img = PILImage.fromarray(img)
            result.append(img.convert("RGB"))
        return result

    # ------------------------------------------------------------------
    # Hookable model (overridable)
    # ------------------------------------------------------------------

    @property
    def hookable_model(self) -> Any:
        """The sub-model to attach hooks to.

        Returns :attr:`model` by default.  Override in subclasses that wrap
        a larger model container (e.g. a CLIP model whose hooks should be
        attached to its vision encoder rather than the top-level object).
        """
        return self.model

    # ------------------------------------------------------------------
    # Hook management (shared implementation)
    # ------------------------------------------------------------------

    def set_hook_transform(self, fn: Callable[[str, Any], Any] | None) -> None:
        """Set or clear a callable applied to activations before CPU transfer."""
        self._hook_transform = fn

    def register_hooks(self, layer_names: list[str]) -> None:
        """Attach forward hooks to the specified layers.

        Hooks store a detached CPU copy of each layer output in
        :attr:`_activations`.  Call :meth:`remove_hooks` when done.

        Parameters
        ----------
        layer_names : list[str]
            Module names to hook.

        Raises
        ------
        RuntimeError
            If the model has not been loaded.
        ValueError
            If any name is not found in the model.
        """
        if self.model is None:
            raise RuntimeError("Model must be loaded before registering hooks.")

        self.remove_hooks()
        self._activations.clear()

        named = dict(self.hookable_model.named_modules())
        missing = [n for n in layer_names if n not in named]
        if missing:
            raise ValueError(f"Layer(s) not found in model: {missing}")

        for name in layer_names:
            module = named[name]

            def _hook(mod: nn.Module, inp: Any, output: Any, _n: str = name) -> None:  # noqa: ARG001
                act = output[0] if isinstance(output, tuple) else output
                if self._hook_transform is not None:
                    act = self._hook_transform(_n, act)
                self._activations[_n] = act.detach().cpu()

            handle = module.register_forward_hook(_hook)
            self._hooks.append(handle)

        logger.debug("Registered {} hooks", len(layer_names))

    def remove_hooks(self) -> None:
        """Remove all registered forward hooks."""
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()
        logger.debug("Removed all hooks")

    def collect_activations(self) -> OrderedDict[str, Tensor]:
        """Return captured activations and clear the buffer.

        Returns
        -------
        OrderedDict[str, Tensor]
        """
        result = OrderedDict(self._activations)
        self._activations.clear()
        return result

    @contextlib.contextmanager
    def collecting(self, hook_transform: Callable[[str, Any], Any] | None = None):
        """Context manager that clears the activation buffer on enter and exit.

        Yields the :meth:`collect_activations` callable so the caller can
        read activations after the forward pass without worrying about
        buffer state leaking between calls.

        Parameters
        ----------
        hook_transform : callable or None
            Optional ``(layer_name, activation) -> transformed`` callable
            temporarily applied before moving activations to CPU.

        Example
        -------
        >>> with backend.collecting() as collect:
        ...     backend.forward(inputs)
        ...     acts = collect()
        """
        prev_transform = self._hook_transform
        if hook_transform is not None:
            self._hook_transform = hook_transform
        self._activations.clear()
        try:
            yield self.collect_activations
        finally:
            self._activations.clear()
            self._hook_transform = prev_transform

    # ------------------------------------------------------------------
    # Layer name normalization
    # ------------------------------------------------------------------

    @staticmethod
    def normalize_layer_name(raw_name: str) -> str:
        """Convert a raw module name to a normalized identifier.

        Parameters
        ----------
        raw_name : str
            E.g. ``"blocks.11.attn.proj"``.

        Returns
        -------
        str
            E.g. ``"blocks_11_attn_proj"``.
        """
        name = raw_name.replace(".", "_")
        return re.sub(r"[^a-zA-Z0-9_]", "_", name)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _move_to_device(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Move all Tensor values in *inputs* to :attr:`device`."""
        from torch import Tensor  # type: ignore

        non_blocking = self.device.type == "cuda"
        return {
            k: v.to(self.device, non_blocking=non_blocking) if isinstance(v, Tensor) else v for k, v in inputs.items()
        }
