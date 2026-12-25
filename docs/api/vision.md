# Vision

DNN vision representation module.

## VisionData

`VisionData` stores unique-stimulus representations keyed by `(model, module_name)`
and aligns them to `output_order` on access. Use `filter(mask)` to return a
filtered `VisualRepresentations` collection and `get_array(name, model=...)`
(alias for `by_module`) to retrieve a single aligned array. Extraction methods
accept optional `hook_transform` and `output_dtype` arguments for in-hook
reductions and dtype conversion before transferring activations to NumPy.

```{eval-rst}
.. autoclass:: vneurotk.vision.data.VisionData
   :members:
```
## VisionModel

```{eval-rst}
.. autoclass:: vneurotk.vision.model.base.VisionModel
   :members:
```
## Backend interface

Concrete backends are normally selected through `VisionModel`; `BaseBackend` documents the interface implemented by each backend.

```{eval-rst}
.. autoclass:: vneurotk.vision.model.backend.base.BaseBackend
```
```{eval-rst}
.. autoclass:: vneurotk.vision.model.backend.transformers_backend.TransformersBackend
```
```{eval-rst}
.. autoclass:: vneurotk.vision.model.backend.timm_backend.TimmBackend
```
```{eval-rst}
.. autoclass:: vneurotk.vision.model.backend.thingsvision_backend.ThingsVisionBackend
```

## Model and module utilities

```{eval-rst}
.. autofunction:: vneurotk.vision.model.base.print_modules
```
```{eval-rst}
.. autoclass:: vneurotk.vision._cache.CachedModel
   :members:
```
```{eval-rst}
.. autofunction:: vneurotk.vision._cache.find_cached_models
```
```{eval-rst}
.. autofunction:: vneurotk.vision._cache.print_cached_models
```

## Module Selectors

```{eval-rst}
.. autoclass:: vneurotk.vision.model.selector.ModuleSelector
   :members:
```
```{eval-rst}
.. autoclass:: vneurotk.vision.model.selector.BlockLevelSelector
   :members:
```
```{eval-rst}
.. autoclass:: vneurotk.vision.model.selector.AllLeafSelector
   :members:
```
```{eval-rst}
.. autoclass:: vneurotk.vision.model.selector.CustomSelector
   :members:
```
## Representations

```{eval-rst}
.. autoclass:: vneurotk.vision.representation.visual_representations.VisualRepresentations
   :members:
```
```{eval-rst}
.. autoclass:: vneurotk.vision.representation.visual_representations.VisualRepresentation
   :members:
```
## Image Source

```{eval-rst}
.. autoclass:: vneurotk.vision.image_source.ImageSource
   :members:
```
## Metadata

```{eval-rst}
.. autoclass:: vneurotk.vision.meta.ExtractionProvenance
   :members:
```
```{eval-rst}
.. autoclass:: vneurotk.vision.meta.ModelInfo
   :members:
```
```{eval-rst}
.. autoclass:: vneurotk.vision.meta.ModuleInfo
   :members:
```