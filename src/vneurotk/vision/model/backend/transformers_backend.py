"""HuggingFace Transformers vision model backend."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:
    import torch

from vneurotk.vision.meta import ModelInfo
from vneurotk.vision.model.backend.base import BaseBackend

__all__ = ["TransformersBackend"]


class TransformersBackend(BaseBackend):
    """Backend powered by HuggingFace ``transformers``.

    Supports any vision model loadable via ``AutoModel.from_pretrained()``.
    CLIP and SigLIP models are detected by name and loaded with the
    appropriate model class; all hook management uses :attr:`hookable_model`.

    Parameters
    ----------
    device : str or torch.device
        Inference device (default ``"cpu"``).
    revision : str or None
        Optional HuggingFace model revision / commit hash.
    local_files_only : bool
        If ``True``, load only from local cache without network access.
    torch_dtype : Any, optional
        Optional dtype passed to ``from_pretrained`` (e.g. ``torch.bfloat16``).
    """

    def __init__(
        self,
        device: str | torch.device = "cpu",
        *,
        revision: str | None = None,
        local_files_only: bool = False,
        torch_dtype: Any = None,
    ) -> None:
        super().__init__(device)
        self._revision = revision
        self._local_files_only = local_files_only
        self._torch_dtype = torch_dtype
        self._model_name: str = ""
        self._processor = None

    # ------------------------------------------------------------------
    # BaseBackend interface
    # ------------------------------------------------------------------

    def load(self, model_name: str, pretrained: bool = True) -> None:
        """Load a HuggingFace vision model.

        Parameters
        ----------
        model_name : str
            HuggingFace model ID, e.g. ``"openai/clip-vit-base-patch32"``
            or ``"facebook/dinov2-base"``.
        pretrained : bool
            If ``False``, load with randomized weights (for testing).
        """
        import torch

        try:
            import transformers
            from transformers import (
                AutoConfig,
                AutoModel,
                AutoProcessor,
                CLIPProcessor,
                CLIPVisionModelWithProjection,
                SiglipVisionModel,
            )
        except ImportError as exc:
            raise ImportError(
                "transformers is required for TransformersBackend. Install it with: pip install 'vneurotk[vision]'"
            ) from exc

        siglip2_vision_cls: Any = getattr(transformers, "Siglip2VisionModel", None)

        logger.info("Loading transformers model: {} (pretrained={})", model_name, pretrained)

        load_kwargs: dict[str, Any] = {}
        if self._revision is not None:
            load_kwargs["revision"] = self._revision
        if self._local_files_only:
            load_kwargs["local_files_only"] = True

        model_load_kwargs: dict[str, Any] = {"use_safetensors": True, **load_kwargs}
        if self._torch_dtype is not None:
            model_load_kwargs["torch_dtype"] = self._torch_dtype

        config = AutoConfig.from_pretrained(model_name, **load_kwargs)
        model_type = str(getattr(config, "model_type", "") or "").lower()
        if model_type in ("clip", "clip_vision_model"):
            is_clip, is_siglip, is_siglip2 = True, False, False
        elif model_type in ("siglip2", "siglip2_vision_model"):
            is_clip, is_siglip, is_siglip2 = False, False, True
        elif model_type in ("siglip", "siglip_vision_model"):
            is_clip, is_siglip, is_siglip2 = False, True, False
        elif model_type:
            is_clip = is_siglip = is_siglip2 = False
        else:
            n = model_name.lower()
            is_clip = "clip" in n
            is_siglip2 = "siglip2" in n
            is_siglip = "siglip" in n and not is_siglip2

        if is_clip:
            self._processor = CLIPProcessor.from_pretrained(model_name, **load_kwargs)
            if pretrained:
                self.model = CLIPVisionModelWithProjection.from_pretrained(model_name, **model_load_kwargs)
            else:
                self.model = CLIPVisionModelWithProjection(getattr(config, "vision_config", config))
        elif is_siglip2:
            self._processor = AutoProcessor.from_pretrained(model_name, **load_kwargs)
            if siglip2_vision_cls is not None:
                if pretrained:
                    self.model = siglip2_vision_cls.from_pretrained(model_name, **model_load_kwargs)
                else:
                    self.model = siglip2_vision_cls(getattr(config, "vision_config", config))
            elif pretrained:
                self.model = AutoModel.from_pretrained(model_name, **model_load_kwargs)
            else:
                self.model = AutoModel.from_config(config)
        elif is_siglip:
            self._processor = AutoProcessor.from_pretrained(model_name, **load_kwargs)
            if pretrained:
                self.model = SiglipVisionModel.from_pretrained(model_name, **model_load_kwargs)
            else:
                self.model = SiglipVisionModel(getattr(config, "vision_config", config))
        else:
            self._processor = AutoProcessor.from_pretrained(model_name, **load_kwargs)
            if pretrained:
                self.model = AutoModel.from_pretrained(model_name, **model_load_kwargs)
            else:
                self.model = AutoModel.from_config(config)

        model: Any = self.model
        model.eval()
        try:
            model.to(self.device)
        except (ValueError, RuntimeError) as e:
            if self.device.type != "cpu":
                logger.warning("Moving model to {} failed ({}), falling back to CPU", self.device, e)
                self.device = torch.device("cpu")
                model.to(self.device)
            else:
                raise

        self._model_name = model_name
        self._pretrained = pretrained
        logger.info("Loaded transformers model: {}", model_name)

    def preprocess(self, image: Any) -> dict[str, Any]:
        """Preprocess one image or a list of images.

        Parameters
        ----------
        image : PIL.Image.Image or np.ndarray or list of these
            Single image or batch of images.

        Returns
        -------
        dict[str, Any]
            Processor output dict with batched ``pixel_values`` shape
            ``(B, C, H, W)`` and any other required inputs.
        """
        imgs = self._load_images(image)
        if self._processor is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        inputs = self._processor(images=imgs, return_tensors="pt")
        return dict(inputs)

    def forward(self, inputs: dict[str, Any]) -> Any:
        """Run the model forward pass.

        Parameters
        ----------
        inputs : dict[str, Any]
            Output of :meth:`preprocess`.

        Returns
        -------
        Any
            HuggingFace ``ModelOutput`` or ``Tensor``.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        moved = self._move_to_device(inputs)
        import torch

        with torch.inference_mode():
            return self.model(**moved)

    def get_model_meta(self) -> ModelInfo:
        """Return ModelInfo for the loaded transformers model."""
        return ModelInfo(model_id=self._model_name, backend="transformers")

    def dependency_names(self) -> tuple[str, ...]:
        """Return Transformers extraction dependencies."""
        return ("torch", "transformers", "Pillow")

    def get_model_revision(self) -> str:
        """Return an immutable loaded-weight revision when pretrained weights were used."""
        if self._pretrained is not True:
            return "unknown"
        return super().get_model_revision()

    def get_preprocessing_description(self) -> str:
        """Describe the locally loaded processor without registry access."""
        if self._processor is None:
            return "unknown"
        cls_name = type(self._processor).__name__
        image_processor = getattr(self._processor, "image_processor", self._processor)
        details: list[str] = []
        fields = (
            "do_resize",
            "size",
            "do_center_crop",
            "crop_size",
            "do_rescale",
            "rescale_factor",
            "do_normalize",
            "image_mean",
            "image_std",
            "resample",
        )
        for name in fields:
            value = getattr(image_processor, name, None)
            if value is not None:
                serialized = json.dumps(
                    value,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    default=str,
                )
                details.append(f"{name}={serialized}")
        return cls_name if not details else f"{cls_name}({';'.join(details)})"

    # ------------------------------------------------------------------
    # Hook management override — uses hookable_model for CLIP sub-encoders
    # ------------------------------------------------------------------

    def register_hooks(self, layer_names: list[str]) -> None:
        """Attach hooks on :attr:`hookable_model`.

        Parameters
        ----------
        layer_names : list[str]
            Module names as returned by :meth:`enumerate_modules`.
        """
        if self.model is None:
            raise RuntimeError("Model must be loaded before registering hooks.")

        self.remove_hooks()
        self._activations.clear()

        import torch.nn as nn
        from torch import Tensor

        named = dict(self.hookable_model.named_modules())
        missing = [n for n in layer_names if n not in named]
        if missing:
            raise ValueError(f"Layer(s) not found in model: {missing}")

        for name in layer_names:
            module = named[name]

            def _hook(mod: nn.Module, inp: Any, output: Any, _n: str = name) -> None:  # noqa: ARG001
                act = output[0] if isinstance(output, tuple) else output
                if hasattr(act, "last_hidden_state"):
                    act = act.last_hidden_state
                if isinstance(act, Tensor):
                    if self._hook_transform is not None:
                        act = self._hook_transform(_n, act)
                    self._activations[_n] = act.detach().cpu()
                else:
                    logger.warning("Skipping non-Tensor activation from module '{}' (type={})", _n, type(act).__name__)

            handle = module.register_forward_hook(_hook)
            self._hooks.append(handle)

        logger.debug("Registered {} hooks", len(layer_names))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
