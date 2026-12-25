"""VisionModel — unified entry point for DNN feature extraction."""

from __future__ import annotations

import contextlib
import importlib
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import numpy as np
from loguru import logger
from tqdm.auto import tqdm

from vneurotk.vision.image_source import ImageSource
from vneurotk.vision.meta import ExtractionProvenance
from vneurotk.vision.model.backend.base import BaseBackend
from vneurotk.vision.model.selector import BlockLevelSelector, CustomSelector, ModuleSelector
from vneurotk.vision.representation.visual_representations import (
    VisualRepresentation,
    VisualRepresentations,
)

__all__ = ["VisionModel", "print_modules"]

DEFAULT_BATCH_SIZE = 32

_BACKEND_REGISTRY: dict[str, str | type[BaseBackend]] = {
    "timm": "vneurotk.vision.model.backend.timm_backend:TimmBackend",
    "transformers": "vneurotk.vision.model.backend.transformers_backend:TransformersBackend",
    "thingsvision": "vneurotk.vision.model.backend.thingsvision_backend:ThingsVisionBackend",
}


def _tensor_to_numpy(act: Any, output_dtype: str | np.dtype | None = None) -> np.ndarray:
    """Convert a detached CPU tensor to a NumPy array, casting bfloat16 first."""
    if hasattr(act, "dtype") and str(act.dtype) == "torch.bfloat16":
        act = act.float()
    arr = act.numpy()
    if output_dtype is not None:
        arr = arr.astype(output_dtype, copy=False)
    return arr


class VisionModel:
    """Unified interface for extracting DNN activations from images.

    Composes a :class:`~vneurotk.vision.model.backend.base.BaseBackend`
    and a :class:`~vneurotk.vision.model.selector.ModuleSelector`.
    Activations are returned as-is; any further processing (pooling,
    embedding, etc.) is left to the user.

    Parameters
    ----------
    model_id : str
        Model identifier passed directly to the backend, e.g.
        ``"facebook/dinov2-base"`` (transformers) or ``"resnet50"`` (timm).
    backend : str
        Backend to use: ``"transformers"`` (default), ``"timm"``, or
        ``"thingsvision"``.
    selector : ModuleSelector or None
        Layer selection strategy.  Defaults to
        :class:`~vneurotk.vision.model.selector.BlockLevelSelector`.
    device : str
        Inference device (default ``"cpu"``).
    pretrained : bool
        Load pretrained weights (default ``True``).
    """

    def __init__(
        self,
        model_id: str,
        backend: str = "transformers",
        selector: ModuleSelector | None = None,
        device: str = "cpu",
        pretrained: bool = True,
        **backend_kwargs: Any,
    ) -> None:
        self._selector = selector or BlockLevelSelector()

        self._backend = self._build_backend(backend, device, **backend_kwargs)
        self._backend.load(model_id, pretrained=pretrained)

        self._bind_selector()
        self._provenance = self._build_provenance()
        self._provenance_is_caller_supplied = False

        logger.info(
            "VisionModel ready | model={} | backend={} | modules={}",
            model_id,
            backend,
            len(self._module_names),
        )

    # ------------------------------------------------------------------
    # Class-method constructor
    # ------------------------------------------------------------------

    @classmethod
    def from_model(
        cls,
        model: Any,
        backend: BaseBackend,
        selector: ModuleSelector | None = None,
        provenance: ExtractionProvenance | None = None,
    ) -> VisionModel:
        """Build a VisionModel from an already-loaded model.

        Parameters
        ----------
        model : nn.Module
            Pre-loaded PyTorch model.
        backend : BaseBackend
            Backend instance with *model* already assigned.
        selector : ModuleSelector or None
            Defaults to :class:`BlockLevelSelector`.
        provenance : ExtractionProvenance or None
            Explicit metadata for a caller-supplied model. If omitted, locally
            discoverable backend metadata is used and unavailable fields remain
            ``"unknown"``.

        Returns
        -------
        VisionModel
        """
        inst = object.__new__(cls)
        inst._selector = selector or BlockLevelSelector()
        inst._backend = backend
        inst._backend.model = model

        inst._bind_selector()
        inst._provenance = provenance if provenance is not None else inst._build_provenance()
        inst._provenance_is_caller_supplied = provenance is not None
        return inst

    # ------------------------------------------------------------------
    # Internal setup
    # ------------------------------------------------------------------

    def _bind_selector(self) -> None:
        """Select modules, register hooks, and build the module-type map.

        Called by ``__init__``, ``from_model``, and ``set_selector`` so the
        wiring logic lives in exactly one place.
        """
        modules = self._backend.enumerate_modules()
        module_names = self._selector.select(modules)
        self._backend.register_hooks(module_names)
        self._module_names = module_names
        self._module_type_map = {module.name: module.module_type for module in modules}

    def _build_provenance(self) -> ExtractionProvenance:
        """Build provenance from backend state and the active selector."""
        return self._backend.get_extraction_provenance(selector=self._selector.describe())

    # ------------------------------------------------------------------
    # Extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _is_image_source(image: Any) -> bool:
        """Return True for Mapping / StimulusSet / custom ImageSource, False for single images."""
        from vneurotk.core.stimulus import StimulusSet

        if isinstance(image, (Mapping, StimulusSet)):
            return True
        if isinstance(image, (str, bytes, bytearray, np.ndarray, list, tuple)):
            return False
        if hasattr(image, "detach") or hasattr(image, "convert"):
            return False
        return isinstance(image, ImageSource) and (
            callable(getattr(image, "keys", None))
            or hasattr(image, "unique_ids")
            or callable(getattr(image, "items", None))
        )

    @staticmethod
    def _normalize_images(image: Any) -> Mapping[Any, Any] | ImageSource:
        """Normalise any supported input type to a mapping or ``ImageSource``.

        Parameters
        ----------
        image : Mapping, ImageSource, or single image
            ``Mapping`` / ``ImageSource`` → returned as-is.
            Single image (PIL, ndarray, str, Path, Tensor) → ``{0: image}``.

        Returns
        -------
        Mapping or ImageSource

        Raises
        ------
        TypeError
            If *image* is a ``list`` or ``tuple``.  Use ``{0: img0, 1: img1, …}``
            or any mapping with meaningful stim IDs instead — a sequence would
            silently assign integer stim IDs that won't align with
            ``BaseData.trial_stim_ids``.
        """
        if isinstance(image, (list, tuple)):
            raise TypeError(
                "batch input requires a dict mapping stim_id → image (or Mapping / ImageSource); "
                f"got a {type(image).__name__}.  Use {{0: img0, 1: img1, …}} for integer stim IDs, "
                "or {name: img, …} for named stimuli."
            )
        if VisionModel._is_image_source(image):
            return image
        return {0: image}

    def extract(
        self,
        image: Any,
        batch_size: int = DEFAULT_BATCH_SIZE,
        show_progress: bool = True,
        *,
        stimulus_content_hash: str | None = None,
        hook_transform: Callable[[str, Any], Any] | None = None,
        output_dtype: str | np.dtype | None = None,
    ) -> VisualRepresentations:
        """Extract DNN activations for one image or a collection of stimuli.

        Parameters
        ----------
        image : PIL.Image.Image, np.ndarray, str, Path, Mapping, or ImageSource
            Single image → ``n_sample=1``, ``stim_id=0``.
            ``Mapping`` or ``ImageSource`` mapping stim_ids to images →
            ``n_sample=len(image)``.
            String / ``pathlib.Path`` values are opened automatically.
            ``list`` and ``tuple`` are **not** accepted — use a mapping with
            explicit stim IDs to preserve alignment with ``BaseData.trial_stim_ids``.
        batch_size : int
            Number of images per GPU forward pass.  Default 32.
            Ignored for single-image input.
        show_progress : bool
            Display a tqdm progress bar over batches.  Automatically
            suppressed for single-image input.  Default ``True``.
        stimulus_content_hash : str or None
            Optional caller-computed digest of the ordered stimulus content.
            VneuroTK does not read or hash images implicitly.
        hook_transform : callable or None
            Optional ``(layer_name, activation) -> transformed`` callable applied
            in the forward hook before CPU transfer.
        output_dtype : str or np.dtype or None
            Optional NumPy dtype to cast extracted activations to.

        Returns
        -------
        VisualRepresentations
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        images = self._normalize_images(image)
        is_single = not self._is_image_source(image)
        return self.extract_for_modules(
            images,
            self._module_names,
            batch_size=1 if is_single else batch_size,
            show_progress=False if is_single else show_progress,
            stimulus_content_hash=stimulus_content_hash,
            hook_transform=hook_transform,
            output_dtype=output_dtype,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def model_id(self) -> str:
        """Model identifier (e.g. ``'facebook/dinov2-base'``, ``'resnet50'``)."""
        return self._backend.get_model_meta().model_id

    @property
    def provenance(self) -> ExtractionProvenance:
        """Base extraction provenance, excluding an optional stimulus hash."""
        return self._provenance

    @property
    def module_names(self) -> list[str]:
        """Names of all currently hooked modules."""
        return list(self._module_names)

    @property
    def module_list(self) -> list:
        """All modules available in the loaded model.

        Returns
        -------
        list[ModuleInfo]
            One entry per named module, ordered as ``model.named_modules()``.
            Each entry exposes ``.name``, ``.module_type``, ``.depth``,
            and ``.n_params``.
        """
        return self._backend.enumerate_modules()

    # ------------------------------------------------------------------
    # Inspection & reconfiguration
    # ------------------------------------------------------------------

    def print_modules(self, max_depth: int | None = None, console: Any = None) -> None:
        """Print a tree-style summary of all model modules.

        Parameters
        ----------
        max_depth : int or None
            Maximum nesting depth to display.  ``None`` shows all levels.
        console : rich.console.Console or None
            Rich console to use for output.  Pass ``Console(record=True)`` to
            capture the output for SVG / HTML export.
        """
        _print_modules(self.module_list, max_depth=max_depth, console=console)

    @staticmethod
    def _filter_modules(
        module_list: list,
        types: set[str],
        names: set[str],
    ) -> list:
        """Filter *module_list* by module type and/or exact name.

        Returns all modules whose ``module_type`` is in *types* OR whose
        ``name`` is in *names*.  Both sets may be empty; an entry matches if
        it satisfies at least one non-empty criterion.

        Parameters
        ----------
        module_list : list[ModuleInfo]
            Full module list from :attr:`module_list`.
        types : set[str]
            ``module_type`` values to include.
        names : set[str]
            Exact ``name`` values to include.

        Returns
        -------
        list[ModuleInfo]
            Ordered subset of *module_list* (preserves original order).
        """
        return [m for m in module_list if (types and m.module_type in types) or (names and m.name in names)]

    def set_selector(
        self,
        selector: ModuleSelector | list | None = None,
        *,
        module_type: str | list[str] | None = None,
        module_name: str | list[str] | None = None,
    ) -> None:
        """Replace the layer selector and re-register hooks.

        Accepts the following forms (combinable):

        - ``set_selector(BlockLevelSelector())`` — explicit selector object
        - ``set_selector(["layer.0", "layer.1"])`` — list of module names / ModuleInfo
        - ``set_selector(module_type="Dinov2Layer")`` — all modules of that type
        - ``set_selector(module_type=["Dinov2Layer", "LayerNorm"])`` — multiple types
        - ``set_selector(module_name="encoder.layer.3")`` — single module by name
        - ``set_selector(module_name=["enc.0", "enc.6"])`` — multiple names
        - ``set_selector(module_type="Dinov2Layer", module_name="layernorm")``
          — union of both filters

        *selector* and (*module_type* / *module_name*) are mutually exclusive.

        Parameters
        ----------
        selector : ModuleSelector, list, or None
            Explicit selector object or list of module names / ModuleInfo objects.
        module_type : str, list[str], or None
            Hook all modules whose ``module_type`` is in this set.
        module_name : str, list[str], or None
            Hook modules whose ``name`` is in this set (exact match).

        Raises
        ------
        ValueError
            If no arguments are supplied, *selector* is combined with filters,
            or the resulting module list is empty.
        """
        using_filters = module_type is not None or module_name is not None
        if selector is None and not using_filters:
            raise ValueError("Provide selector, module_type, or module_name.")
        if selector is not None and using_filters:
            raise ValueError("selector is mutually exclusive with module_type/module_name.")

        if using_filters:
            types = {module_type} if isinstance(module_type, str) else set(module_type or [])
            names = {module_name} if isinstance(module_name, str) else set(module_name or [])
            matched = self._filter_modules(self.module_list, types, names)
            if not matched:
                raise ValueError(
                    f"No modules matched module_type={module_type!r}, "
                    f"module_name={module_name!r}. "
                    f"Available types: {sorted({m.module_type for m in self.module_list})}"
                )
            selector = CustomSelector(matched)
        elif isinstance(selector, list):
            selector = CustomSelector(selector)

        assert selector is not None
        self._selector = selector
        self._bind_selector()
        self._provenance = (
            replace(self._provenance, selector=self._selector.describe())
            if self._provenance_is_caller_supplied
            else self._build_provenance()
        )
        logger.info("Selector updated | modules={}", len(self._module_names))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def extract_for_modules(
        self,
        images: Mapping[Any, Any] | ImageSource,
        module_names: list[str],
        batch_size: int,
        show_progress: bool = True,
        *,
        stimulus_content_hash: str | None = None,
        hook_transform: Callable[[str, Any], Any] | None = None,
        output_dtype: str | np.dtype | None = None,
    ) -> VisualRepresentations:
        """Extract activations for a subset of modules without altering state.

        Temporarily re-registers hooks for *module_names*, runs extraction,
        then restores the original hook configuration.

        Parameters
        ----------
        images : Mapping or ImageSource
            ``{stim_id: image}`` mapping or lazy ``ImageSource``.
        module_names : list[str]
            Subset of module names to extract.
        batch_size : int
            Images per forward pass.
        show_progress : bool
            Show tqdm progress bar.
        stimulus_content_hash : str or None
            Optional caller-computed stimulus content digest.
        hook_transform : callable or None
            Optional ``(layer_name, activation) -> transformed`` callable applied
            in the forward hook before CPU transfer.
        output_dtype : str or np.dtype or None
            Optional NumPy dtype to cast extracted activations to.

        Returns
        -------
        VisualRepresentations
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        provenance = replace(self._provenance, stimulus_content_hash=stimulus_content_hash)
        with self._hooked_for(module_names):
            return self._extract_batch(
                images,
                batch_size=batch_size,
                show_progress=show_progress,
                provenance=provenance,
                hook_transform=hook_transform,
                output_dtype=output_dtype,
            )

    @contextlib.contextmanager
    def _hooked_for(self, module_names: list[str]):
        """Temporarily re-register hooks for *module_names*, then restore."""
        original = self._module_names
        self._backend.register_hooks(module_names)
        self._module_names = module_names
        try:
            yield
        finally:
            self._backend.register_hooks(original)
            self._module_names = original

    def _build_vr_list(
        self,
        stim_ids: list,
        features: dict[str, np.ndarray],
        provenance: ExtractionProvenance | None = None,
    ) -> list[VisualRepresentation]:
        """Assemble VisualRepresentation objects from batched features.

        Pairs each layer's activation array with *stim_ids*, using the
        current model metadata and module-type map.  The caller guarantees
        that rows in every array are aligned to *stim_ids* in the same order.

        Parameters
        ----------
        stim_ids : list
            Ordered stimulus IDs produced by :meth:`_prepare_images`.
        features : dict[str, np.ndarray]
            Layer name → activation array of shape ``(n_stim, ...)``.

        Returns
        -------
        list[VisualRepresentation]
        """
        model_meta = self._backend.get_model_meta()
        provenance = provenance or self._provenance
        return [
            VisualRepresentation(
                model=model_meta.model_id,
                module_name=layer,
                module_type=self._module_type_map.get(layer, ""),
                stim_ids=stim_ids,
                array=arr,
                provenance=provenance,
            )
            for layer, arr in features.items()
        ]

    @staticmethod
    def _extract_stim_ids(images: Any) -> list[Any]:
        """Return ordered stimulus IDs from a Mapping or ImageSource."""
        if isinstance(images, Mapping):
            return list(images.keys())
        if hasattr(images, "keys") and callable(images.keys):
            return list(images.keys())
        if hasattr(images, "unique_ids"):
            return list(images.unique_ids)
        return list(images)

    @staticmethod
    def _open_context(images: Any) -> contextlib.AbstractContextManager[Any]:
        """Enter ``.open()`` on an underlying lazy HDF5 source when available."""
        from pathlib import Path

        candidate = images
        seen: set[int] = set()
        while candidate is not None and id(candidate) not in seen:
            seen.add(id(candidate))
            open_fn = getattr(candidate, "open", None)
            if not isinstance(candidate, Path) and callable(open_fn):
                return open_fn()
            if hasattr(candidate, "source"):
                candidate = candidate.source
            elif hasattr(candidate, "stimuli"):
                candidate = candidate.stimuli
            else:
                break
        return contextlib.nullcontext()

    @staticmethod
    def _resolve_one_image(img: Any) -> Any:
        """Open a string/Path image inside a context manager; pass other objects through."""
        from pathlib import Path

        from PIL import Image as PILImage

        if isinstance(img, (str, Path)):
            with PILImage.open(img) as opened:
                return opened.convert("RGB")
        return img

    def _extract_batch(
        self,
        images: Any,
        batch_size: int,
        show_progress: bool = False,
        provenance: ExtractionProvenance | None = None,
        *,
        hook_transform: Callable[[str, Any], Any] | None = None,
        output_dtype: str | np.dtype | None = None,
    ) -> VisualRepresentations:
        stim_ids = self._extract_stim_ids(images)
        n_total = len(stim_ids)
        if n_total == 0:
            logger.info("Extracted | n=0 | batch_size={} | modules=0", batch_size)
            return VisualRepresentations([])

        n_chunks = (n_total + batch_size - 1) // batch_size
        iterator = tqdm(
            range(0, n_total, batch_size),
            total=n_chunks,
            desc="VisionModel",
            unit="batch",
            disable=not show_progress or n_chunks <= 1,
        )
        out: dict[str, np.ndarray] = {}
        with self._open_context(images):
            for start in iterator:
                batch_ids = stim_ids[start : start + batch_size]
                chunk = [self._resolve_one_image(images[sid]) for sid in batch_ids]
                if hook_transform is None and output_dtype is None:
                    chunk_feats = self._forward_chunk(chunk)
                else:
                    chunk_feats = self._forward_chunk(
                        chunk,
                        hook_transform=hook_transform,
                        output_dtype=output_dtype,
                    )
                for layer, arr in chunk_feats.items():
                    if layer not in out:
                        out[layer] = np.empty((n_total, *arr.shape[1:]), dtype=arr.dtype)
                    out[layer][start : start + len(arr)] = arr

        vr_list = self._build_vr_list(stim_ids, out, provenance=provenance)
        logger.info(
            "Extracted | n={} | batch_size={} | modules={}",
            n_total,
            batch_size,
            len(vr_list),
        )
        return VisualRepresentations(vr_list)

    def _run_batches(
        self,
        loaded: list,
        batch_size: int,
        show_progress: bool = False,
        *,
        hook_transform: Callable[[str, Any], Any] | None = None,
        output_dtype: str | np.dtype | None = None,
    ) -> dict[str, np.ndarray]:
        """Run batched forward passes into pre-allocated activation arrays.

        Parameters
        ----------
        loaded : list
            Pre-loaded images (PIL / ndarray / Tensor).
        batch_size : int
            Images per forward pass.
        show_progress : bool
            Show tqdm progress bar.

        Returns
        -------
        dict[str, np.ndarray]
            Layer name → activation array of shape ``(n_images, ...)``.
        """
        n_total = len(loaded)
        if n_total == 0:
            return {}
        out: dict[str, np.ndarray] = {}
        n_chunks = (n_total + batch_size - 1) // batch_size
        iterator = tqdm(
            range(0, n_total, batch_size),
            total=n_chunks,
            desc="VisionModel",
            unit="batch",
            disable=not show_progress or n_chunks <= 1,
        )
        for start in iterator:
            chunk = loaded[start : start + batch_size]
            if hook_transform is None and output_dtype is None:
                chunk_feats = self._forward_chunk(chunk)
            else:
                chunk_feats = self._forward_chunk(
                    chunk,
                    hook_transform=hook_transform,
                    output_dtype=output_dtype,
                )
            for layer, arr in chunk_feats.items():
                if layer not in out:
                    out[layer] = np.empty((n_total, *arr.shape[1:]), dtype=arr.dtype)
                out[layer][start : start + len(arr)] = arr
        return out

    @staticmethod
    def _prepare_images(images: Mapping[Any, Any] | ImageSource) -> tuple[list[Any], list[Any]]:
        """Resolve image sources and return (stim_ids, loaded_images).

        Handles string and Path entries by opening them with PIL.
        Already-loaded images (PIL, ndarray, Tensor) pass through unchanged.

        Parameters
        ----------
        images : Mapping or ImageSource
            ``{stim_id: image_or_path}`` mapping.

        Returns
        -------
        tuple[list, list]
            ``(stim_ids, loaded_images)`` in the same order as *images*.
        """
        stim_ids = VisionModel._extract_stim_ids(images)
        loaded = [VisionModel._resolve_one_image(images[sid]) for sid in stim_ids]
        return stim_ids, loaded

    def _forward_chunk(
        self,
        images: list[Any],
        *,
        hook_transform: Callable[[str, Any], Any] | None = None,
        output_dtype: str | np.dtype | None = None,
    ) -> dict[str, np.ndarray]:
        """Run one forward pass and return batched activations per layer.

        Parameters
        ----------
        images : list
            Batch of images (PIL / ndarray / str / Path).
        hook_transform : callable or None
            Optional ``(layer_name, activation) -> transformed`` callable.
        output_dtype : str or np.dtype or None
            Optional NumPy dtype to cast activations to.

        Returns
        -------
        dict[str, np.ndarray]
            Layer name → array of shape ``(B, ...)``.
        """
        inputs = self._backend.preprocess(images)
        collecting_cm = (
            self._backend.collecting(hook_transform=hook_transform)
            if hook_transform is not None
            else self._backend.collecting()
        )
        with collecting_cm as collect:
            self._backend.forward(inputs)
            activations = collect()
        return {name: _tensor_to_numpy(act, output_dtype=output_dtype) for name, act in activations.items()}

    @classmethod
    def register_backend(cls, name: str, backend_cls: type[BaseBackend]) -> None:
        """Register a custom backend class under *name*.

        Parameters
        ----------
        name : str
            Key used in the ``backend=`` argument of :class:`VisionModel`.
        backend_cls : type[BaseBackend]
            Backend class to register.  Must be a concrete subclass of
            :class:`~vneurotk.vision.model.backend.base.BaseBackend`.
        """
        _BACKEND_REGISTRY[name] = backend_cls

    @staticmethod
    def _build_backend(backend: str, device: str, **backend_kwargs: Any) -> BaseBackend:
        if backend not in _BACKEND_REGISTRY:
            raise ValueError(f"Unknown backend {backend!r}. Available: {sorted(_BACKEND_REGISTRY)}")
        entry = _BACKEND_REGISTRY[backend]
        if isinstance(entry, str):
            module_path, class_name = entry.rsplit(":", 1)
            BackendClass: type[BaseBackend] = getattr(importlib.import_module(module_path), class_name)
        else:
            BackendClass = entry
        return BackendClass(device=device, **backend_kwargs)


def print_modules(layers: list, max_depth: int | None = None, console: Any = None) -> None:
    """Print a tree-style summary of model layers.

    Parameters
    ----------
    layers : list[ModuleInfo]
        Module list returned by :attr:`VisionModel.module_list`.
    max_depth : int or None
        Maximum nesting depth to display.  ``None`` shows all levels.
    console : rich.console.Console or None
        Rich console to use for output.  Pass ``Console(record=True)`` to
        capture the output for SVG / HTML export.
    """
    _print_modules(layers, max_depth=max_depth, console=console)


def _print_modules(layers: list, max_depth: int | None = None, console: Any = None) -> None:
    from rich.console import Console as _Console
    from rich.table import Table
    from rich.text import Text

    if console is None:
        console = _Console()

    _COLORS = [
        "red",
        "green",
        "yellow",
        "blue",
        "magenta",
        "cyan",
        "bright_red",
        "bright_green",
        "bright_yellow",
        "bright_blue",
    ]
    type_color_map: dict[str, str] = {}

    def get_color(module_type: str) -> str:
        if module_type not in type_color_map:
            type_color_map[module_type] = _COLORS[len(type_color_map) % len(_COLORS)]
        return type_color_map[module_type]

    filtered = [lay for lay in layers if max_depth is None or lay.depth <= max_depth]
    max_params = max((lay.n_params for lay in filtered), default=1) or 1
    BAR_WIDTH = 8

    def is_last(idx: int) -> bool:
        depth = filtered[idx].depth
        for j in range(idx + 1, len(filtered)):
            if filtered[j].depth < depth:
                return True
            if filtered[j].depth == depth:
                return False
        return True

    def get_prefix(idx: int) -> str:
        depth = filtered[idx].depth
        parts = []
        for d in range(1, depth):
            has_more = False
            for j in range(idx + 1, len(filtered)):
                if filtered[j].depth == d:
                    has_more = True
                    break
                if filtered[j].depth < d:
                    break
            parts.append("│  " if has_more else "   ")
        parts.append("└─ " if is_last(idx) else "├─ ")
        return "".join(parts)

    def fmt_size(n: int) -> str:
        if n >= 1_000_000:
            return f"{n / 1e6:.2f}M"
        if n >= 1_000:
            return f"{n / 1e3:.1f}K"
        if n > 0:
            return str(n)
        return "-"

    table = Table(
        show_header=True,
        header_style="bold",
        box=None,
        padding=(0, 1),
        show_edge=False,
    )
    table.add_column("Module  (⊡ container   • leaf)", min_width=48, no_wrap=True)
    table.add_column("Type", min_width=20)
    table.add_column("Param", justify="right")

    for i, layer in enumerate(filtered):
        color = get_color(layer.module_type)
        short_name = layer.name.split(".")[-1]
        prefix = get_prefix(i)
        label = "• " if layer.is_leaf else "⊡ "

        name_text = Text(label + prefix + short_name)
        if layer.is_leaf and layer.param_shapes:
            shapes = "  ".join(f"{k}:{list(v)}" for k, v in layer.param_shapes.items())
            name_text.append(f"  {shapes}", style="dim")

        bar_len = int(layer.n_params / max_params * BAR_WIDTH)
        param_text = Text()
        param_text.append("█" * bar_len + "░" * (BAR_WIDTH - bar_len), style=color)
        param_text.append(f" {fmt_size(layer.n_params):>6}")

        table.add_row(name_text, Text(layer.module_type, style=color), param_text)

    console.print()
    console.print(table)

    # type legend
    legend_items = [f"[{color}]██[/{color}] {mt}" for mt, color in type_color_map.items()]
    console.print("\nType legend:")
    console.print("  " + "   ".join(legend_items))
