"""Vision storage and view layers for VneuroTK."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from loguru import logger

from vneurotk.core.stimulus import _scalar_identity
from vneurotk.vision.representation.visual_representations import (
    VisualRepresentation,
    VisualRepresentations,
)

if TYPE_CHECKING:
    import h5py


class _SubsetImageSource(Mapping[Any, Any]):
    """Lazy subset view over an image source without eager image loading."""

    def __init__(self, source: Any, ordered_ids: list[Any]) -> None:
        self._source = source
        self._ordered_ids = tuple(ordered_ids)
        self._identity_keys = {_scalar_identity(sid): sid for sid in self._ordered_ids}

    @property
    def source(self) -> Any:
        """Underlying image source wrapped by this subset view."""
        return self._source

    def __len__(self) -> int:
        return len(self._ordered_ids)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._ordered_ids)

    def __contains__(self, key: object) -> bool:
        return _scalar_identity(key) in self._identity_keys

    def __getitem__(self, key: Any) -> Any:
        if _scalar_identity(key) not in self._identity_keys:
            raise KeyError(key)
        return self._source[key]


class VisionData:
    """Aligned storage and view for Visual Representations within a Recording.

    Stores unique-stimulus activations internally as a
    ``dict[(model_id, module_name), VisualRepresentation]`` and re-indexes
    to ``output_order`` (typically ``BaseData.trial_stim_ids``) at read time.

    All storage, HDF5 persistence, and trial-aligned view logic live here;
    there is no separate inner storage class.

    Attributes
    ----------
    db : Any
        Original stimulus image database.
    output_order : np.ndarray
        Sequence of stimulus IDs defining the desired output ordering.
    meta : pd.DataFrame
        Metadata for all stored records: ``model``, ``module_type``,
        ``module_name``, ``shape``.
    """

    def __init__(self, output_order: np.ndarray, vision_db: Any = None) -> None:
        self._records: dict[tuple[str, str], VisualRepresentation] = {}
        self._output_order = np.asarray(output_order)
        self._vision_db = vision_db
        self._align_cache: dict[tuple[str, str], np.ndarray] = {}

    # ------------------------------------------------------------------
    # Storage
    # ------------------------------------------------------------------

    @property
    def db(self) -> Any:
        """Original stimulus image database."""
        return self._vision_db

    @property
    def has_visual_representations(self) -> bool:
        """Whether any VisualRepresentations have been stored."""
        return bool(self._records)

    @property
    def meta(self) -> pd.DataFrame:
        """DataFrame with columns ``model``, ``module_type``, ``module_name``, ``shape``."""
        return VisualRepresentations._build_meta(list(self._records.values()))

    def attach_db(self, db: Any) -> None:
        """Set or replace the image database attached to this VisionData.

        Parameters
        ----------
        db : Any
        """
        self._vision_db = db

    def _store_records(self, visual_representations: VisualRepresentations, overwrite: bool) -> None:
        """Write records into ``_records``, respecting *overwrite*."""
        for vr in visual_representations:
            key = (vr.model, vr.module_name)
            if key in self._records:
                if overwrite:
                    self._records[key] = vr
                    self._align_cache.pop(key, None)
                    logger.info("Overwriting: model={}, module={}", vr.model, vr.module_name)
                else:
                    logger.info(
                        "Skipping existing (overwrite=False): model={}, module={}",
                        vr.model,
                        vr.module_name,
                    )
            else:
                self._records[key] = vr

    @staticmethod
    def _assert_stim_ids_cover_output_order(vr: Any, output_order: np.ndarray) -> None:
        vr_ids = {_scalar_identity(sid) for sid in vr.stim_ids}
        missing: list[Any] = []
        seen_missing: set[tuple[str, Any]] = set()
        for sid in output_order.tolist():
            identity = _scalar_identity(sid)
            if identity not in vr_ids and identity not in seen_missing:
                missing.append(sid)
                seen_missing.add(identity)
        if missing:
            raise ValueError(
                f"VR '{vr.module_name}' (model='{vr.model}') stim_ids do not cover "
                f"output_order. Missing {len(missing)} ID(s): {missing}."
            )

    @staticmethod
    def _assert_unique_stim_ids(vr: VisualRepresentation) -> None:
        if len({_scalar_identity(sid) for sid in vr.stim_ids}) != len(vr.stim_ids):
            raise ValueError(
                f"VisionData stores unique-stimulus representations; VR '{vr.module_name}' "
                f"(model='{vr.model}') contains repeated stim_ids."
            )

    def add(self, visual_representations: VisualRepresentations, overwrite: bool = False) -> None:
        """Add unique source records after validating stimulus coverage.

        Parameters
        ----------
        visual_representations : VisualRepresentations
        overwrite : bool
        """
        if len(visual_representations):
            for vr in visual_representations:
                self._assert_unique_stim_ids(vr)
            self._assert_stim_ids_cover_output_order(visual_representations[0], self._output_order)
        self._store_records(visual_representations, overwrite)

    # ------------------------------------------------------------------
    # Extraction
    # ------------------------------------------------------------------

    def extract_from(
        self,
        model: Any,
        vision_db: Any = None,
        *,
        batch_size: int = 32,
        overwrite: bool = False,
        stimulus_content_hash: str | None = None,
        hook_transform: Callable[[str, Any], Any] | None = None,
        output_dtype: str | np.dtype | None = None,
    ) -> None:
        """Extract DNN features and store them.

        Accepts either a pre-built :class:`~vneurotk.vision.model.base.VisionModel`
        or a model-id string (in which case a VisionModel is built internally with
        default settings — use ``VisionModel`` directly for custom backends/selectors).

        Parameters
        ----------
        model : VisionModel or str
            A configured :class:`~vneurotk.vision.model.base.VisionModel`, or a
            model-id string like ``"facebook/dinov2-base"`` / ``"resnet50"``.
            When a string is given, backend defaults to ``"transformers"``, device
            to ``"cpu"``, and the default :class:`BlockLevelSelector` is used.
        vision_db : Any, optional
            Image source ``{stim_id: image}``.  Uses the already-attached db
            if ``None``.
        batch_size : int
            Images per forward pass.  Default 32.
        overwrite : bool
            Replace existing records for the same ``(model_id, module_name)`` key.
        stimulus_content_hash : str or None
            Optional caller-computed digest attached to records extracted in
            this call.
        hook_transform : callable or None
            Optional ``(layer_name, activation) -> transformed`` callable applied
            before moving activations off-device.
        output_dtype : str or np.dtype or None
            Optional NumPy dtype to cast extracted activations to.

        Raises
        ------
        RuntimeError
            If no image source is available.
        """
        if isinstance(model, str):
            from vneurotk.vision.model.base import VisionModel

            model = VisionModel(model)

        if vision_db is not None:
            if self._vision_db is not None:
                logger.warning("extract_from: replacing existing image database.")
            self._vision_db = vision_db

        if self._vision_db is None:
            raise RuntimeError("No image source available. Pass vision_db= to extract_from().")

        self._run_extraction(
            model,
            self._vision_db,
            batch_size=batch_size,
            overwrite=overwrite,
            stimulus_content_hash=stimulus_content_hash,
            hook_transform=hook_transform,
            output_dtype=output_dtype,
        )

    def _run_extraction(
        self,
        model: Any,
        stimuli: Any,
        batch_size: int,
        overwrite: bool,
        stimulus_content_hash: str | None = None,
        *,
        hook_transform: Callable[[str, Any], Any] | None = None,
        output_dtype: str | np.dtype | None = None,
    ) -> None:
        """Internal: run extraction via *model* and store results."""
        pending = self._pending_modules(model.model_id, model.module_names, overwrite)
        if not pending:
            logger.info(
                "extract_from: all {} modules already extracted for '{}', skipping.",
                len(model.module_names),
                model.model_id,
            )
            return

        images = self._relevant_images(stimuli)
        if len(pending) < len(model.module_names):
            logger.info(
                "extract_from: {}/{} modules missing for '{}', extracting subset.",
                len(pending),
                len(model.module_names),
                model.model_id,
            )
        else:
            logger.info(
                "extract_from: {} stimuli, {} modules, batch_size={}",
                len(images),
                len(model.module_names),
                batch_size,
            )
        extraction_kwargs: dict[str, Any] = {"batch_size": batch_size}
        if stimulus_content_hash is not None:
            extraction_kwargs["stimulus_content_hash"] = stimulus_content_hash
        if hook_transform is not None:
            extraction_kwargs["hook_transform"] = hook_transform
        if output_dtype is not None:
            extraction_kwargs["output_dtype"] = output_dtype
        visual_representations = model.extract_for_modules(images, pending, **extraction_kwargs)

        self.add(visual_representations, overwrite=overwrite)
        logger.info("extract_from done: {} modules stored.", len(self._records))

    def _pending_modules(self, model_id: str, module_names: list[str], overwrite: bool) -> list[str]:
        if overwrite or not self._records:
            return list(module_names)
        return [m for m in module_names if (model_id, m) not in self._records]

    def _relevant_images(self, stimuli: Any) -> _SubsetImageSource:
        unique_ids: list[Any] = []
        seen: set[tuple[str, Any]] = set()
        for sid in self._output_order.tolist():
            identity = _scalar_identity(sid)
            if identity not in seen:
                seen.add(identity)
                unique_ids.append(sid)
        missing = [sid for sid in unique_ids if sid not in stimuli]
        if missing:
            raise ValueError(
                f"Image source does not cover output_order. Missing {len(missing)} stimulus ID(s): {missing}."
            )
        return _SubsetImageSource(stimuli, unique_ids)

    # ------------------------------------------------------------------
    # HDF5 persistence
    # ------------------------------------------------------------------

    def dump(self, f: h5py.File, group_name: str = "vision_store", storage_options: Any = None) -> None:
        """Serialize stored records to an HDF5 group.

        Parameters
        ----------
        f : h5py.File
        group_name : str
        """
        from vneurotk.io._h5_codec import H5StorageOptions, dataset_kwargs, write_scalar_sequence

        options = storage_options or H5StorageOptions()
        vsg = f.create_group(group_name)
        for i, vr in enumerate(self._records.values()):
            grp = vsg.create_group(str(i))
            grp.attrs["model"] = vr.model
            grp.attrs["module_name"] = vr.module_name
            grp.attrs["module_type"] = vr.module_type
            grp.attrs["extraction_provenance"] = vr.provenance.to_json()
            write_scalar_sequence(grp, "stim_ids", vr.stim_ids, context="visual-representation stimulus ID")
            array = vr.array
            grp.create_dataset("array", data=array, **dataset_kwargs(array, options))

    @classmethod
    def from_h5(
        cls,
        f: h5py.File,
        output_order: np.ndarray,
        group_name: str = "vision_store",
        vision_db: Any = None,
        fpath: Any = None,
        file_identity: Any = None,
    ) -> VisionData:
        """Reconstruct from an HDF5 group.

        Parameters
        ----------
        f : h5py.File
        output_order : np.ndarray
        group_name : str
        vision_db : Any, optional
        fpath : Path or str, optional
            File path used to create lazy array loaders.  When provided, activation
            arrays are not loaded into memory until first access.

        Returns
        -------
        VisionData
        """
        from pathlib import Path

        from vneurotk.io._h5_codec import (
            decode_text,
            open_file_identity,
            verify_open_file_identity,
        )

        vd = cls(output_order, vision_db=vision_db)
        if group_name not in f:
            return vd
        vsg = f[group_name]
        records = []
        for key in sorted(vsg.keys(), key=lambda x: int(x)):
            grp = vsg[key]
            import h5py as _h5py

            sid_obj = grp["stim_ids"]
            if isinstance(sid_obj, _h5py.Group):
                from vneurotk.io._h5_codec import read_scalar_sequence

                sids = read_scalar_sequence(grp, "stim_ids")
            else:
                raw_sids = sid_obj[:]
                if raw_sids.dtype.kind in ("S", "O"):
                    sids = [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in raw_sids]
                else:
                    sids = raw_sids.tolist()

            from vneurotk.vision.meta import ExtractionProvenance

            def _text_attr(name: str, _group: Any = grp) -> str:
                return decode_text(_group.attrs[name])

            model_id = _text_attr("model")
            provenance_value = grp.attrs.get("extraction_provenance")
            provenance = (
                ExtractionProvenance.unknown(model_id=model_id)
                if provenance_value is None
                else ExtractionProvenance.from_json(provenance_value)
            )

            if fpath is not None:
                arr_shape = tuple(grp["array"].shape)
                _p, _g, _k = str(Path(fpath)), group_name, key
                _identity = open_file_identity(f) if file_identity is None else file_identity

                def _loader(p: str = _p, g: str = _g, k: str = _k, identity: Any = _identity) -> np.ndarray:
                    import h5py as _h5py

                    with _h5py.File(p, "r") as _f:
                        verify_open_file_identity(_f, identity, p)
                        return _f[g][k]["array"][:]

                records.append(
                    VisualRepresentation(
                        model=model_id,
                        module_name=_text_attr("module_name"),
                        module_type=_text_attr("module_type"),
                        stim_ids=sids,
                        array_loader=_loader,
                        shape=arr_shape,
                        provenance=provenance,
                    )
                )
            else:
                records.append(
                    VisualRepresentation(
                        model=model_id,
                        module_name=_text_attr("module_name"),
                        module_type=_text_attr("module_type"),
                        stim_ids=sids,
                        array=grp["array"][:],
                        provenance=provenance,
                    )
                )
        if records:
            vd._store_records(VisualRepresentations(records), overwrite=False)
        return vd

    # ------------------------------------------------------------------
    # View layer — output_order-aligned indexing
    # ------------------------------------------------------------------

    @property
    def output_order(self) -> np.ndarray:
        """Sequence of stimulus IDs defining the desired output ordering."""
        return self._output_order

    @output_order.setter
    def output_order(self, value: np.ndarray) -> None:
        proposed_order = np.asarray(value)
        self._validate_output_order(proposed_order)
        self._output_order = proposed_order
        self._align_cache.clear()

    def _validate_output_order(self, proposed_order: np.ndarray) -> None:
        """Validate a proposed alignment order without mutating this store."""
        for vr in self._records.values():
            self._assert_stim_ids_cover_output_order(vr, proposed_order)

    def by_module(self, name: str, model: str | None = None) -> np.ndarray:
        """Return the output-order-aligned activation array for *name*.

        Parameters
        ----------
        name : str
        model : str or None
            Disambiguates when multiple models share the same module name.

        Returns
        -------
        np.ndarray
            Shape ``(n_output_order_items, ...)``.
        """
        if model is not None:
            vr = self._records.get((model, name))
            if vr is None:
                raise KeyError(f"Module {name!r} for model {model!r} not found.")
            return self._align_vr(vr)

        matches = [(k[0], vr) for k, vr in self._records.items() if k[1] == name]
        if not matches:
            raise KeyError(f"Module {name!r} not found.")
        if len(matches) > 1:
            models = [m for m, _ in matches]
            raise KeyError(f"Module {name!r} found in {len(matches)} models: {models}. Specify model= to disambiguate.")
        return self._align_vr(matches[0][1])

    def filter(self, mask: pd.Series | np.ndarray) -> VisualRepresentations:
        """Return a :class:`VisualRepresentations` aligned to ``output_order``.

        Always returns a :class:`VisualRepresentations` collection, even when
        *mask* matches a single module.

        Parameters
        ----------
        mask : pd.Series or np.ndarray of bool
            1-D boolean mask aligned to :attr:`meta` rows.
        """
        records = list(self._records.values())
        arr = np.asarray(mask)
        if arr.ndim == 0:
            raise TypeError(
                "Boolean index must be a 1-D array aligned to meta rows. "
                "Got a scalar — did you mean meta['col'] == value instead of 'col' == value?"
            )
        bool_mask = arr.astype(bool)
        filtered = [vr for vr, keep in zip(records, bool_mask, strict=True) if keep]
        aligned = [
            VisualRepresentation(
                model=vr.model,
                module_name=vr.module_name,
                module_type=vr.module_type,
                stim_ids=list(self._output_order),
                array=self._align_vr(vr),
                provenance=vr.provenance,
                _allow_repeated_stim_ids=True,
            )
            for vr in filtered
        ]
        return VisualRepresentations(aligned)

    def get_array(self, name: str, model: str | None = None) -> np.ndarray:
        """Return the output-order-aligned activation array for *name*.

        Alias for :meth:`by_module`.
        """
        return self.by_module(name, model=model)

    def __getitem__(self, key: pd.Series | np.ndarray | str | int) -> np.ndarray | VisualRepresentations:
        """Output-order-aligned indexing.

        Parameters
        ----------
        key : pd.Series, np.ndarray of bool, str, or int
            - ``str``  → look up by module name, return aligned ndarray.
            - ``int``  → positional index, return aligned ndarray.
            - 1-D bool mask → single match returns ndarray; multiple matches
              return :class:`VisualRepresentations` with arrays aligned to
              ``output_order``.

        Raises
        ------
        TypeError
            If *key* is a 0-d boolean scalar (e.g. ``'col' == value``).
        """
        records = list(self._records.values())

        if isinstance(key, str):
            return self.by_module(key)
        if isinstance(key, (int, np.integer)):
            return self._align_vr(records[int(key)])

        arr = np.asarray(key)
        if arr.ndim == 0:
            raise TypeError(
                "Boolean index must be a 1-D array aligned to meta rows. "
                "Got a scalar — did you mean meta['col'] == value instead of 'col' == value?"
            )
        bool_mask = arr.astype(bool)
        filtered = [vr for vr, keep in zip(records, bool_mask, strict=True) if keep]
        if len(filtered) == 1:
            return self._align_vr(filtered[0])
        return self.filter(bool_mask)

    def _align_vr(self, vr: VisualRepresentation) -> np.ndarray:
        """Re-index *vr*'s array to match ``output_order``.

        Uses ``vr._identity_to_idx`` (built once at construction time) rather than
        rebuilding the mapping on every cache miss. Returned arrays are read-only
        to prevent callers from silently mutating the alignment cache.
        """
        key = (vr.model, vr.module_name)
        if key not in self._align_cache:
            indices = np.array(
                [vr._identity_to_idx[_scalar_identity(sid)] for sid in self._output_order],
                dtype=np.intp,
            )
            aligned = vr.array[indices]
            aligned.setflags(write=False)
            self._align_cache[key] = aligned
        return self._align_cache[key]

    def __repr__(self) -> str:
        return f"VisionData({len(self._output_order)} stimuli x {len(self._records)} modules)"
