"""Shared checkpoint normalization for coevolution entry points."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _normalize_state_dict(
    payload: Mapping[Any, Any],
    checkpoint_path: Any,
) -> dict[str, Any]:
    """Validate and normalize a loaded state dict payload.

    Strips a leading ``model.`` prefix from each key (Lightning convention).
    A key collision after stripping is tolerated only when the two tensors
    are bit-identical — Lightning checkpoints sometimes save both
    ``self.bert`` and ``self.model.bert`` where they reference the same
    tensor object. Differing tensors under the same normalized name are a
    real ambiguity and crash loudly.
    """
    import torch

    normalized: dict[str, Any] = {}
    for key, value in payload.items():
        if not isinstance(key, str):
            raise RuntimeError(
                f"Malformed checkpoint {checkpoint_path!r}: state_dict key {key!r} "
                f"has non-string type {type(key)}"
            )
        key_norm = key.removeprefix("model.")
        if not key_norm:
            raise RuntimeError(
                f"Malformed checkpoint {checkpoint_path!r}: empty parameter name "
                f"after normalizing key {key!r}"
            )
        if not torch.is_tensor(value):
            raise RuntimeError(
                f"Malformed checkpoint {checkpoint_path!r}: state_dict[{key!r}] "
                f"has non-tensor type {type(value)}"
            )
        if key_norm in normalized:
            existing = normalized[key_norm]
            if existing.shape != value.shape or not torch.equal(existing, value):
                raise RuntimeError(
                    f"Malformed checkpoint {checkpoint_path!r}: duplicate parameter "
                    f"name {key_norm!r} after stripping 'model.' prefixes — and the "
                    f"two tensors differ in shape or value"
                )
            continue  # bit-identical duplicate, harmless
        normalized[key_norm] = value

    if not normalized:
        raise RuntimeError(
            f"Malformed checkpoint {checkpoint_path!r}: state_dict payload is empty"
        )
    return normalized


def load_state_dict_from_checkpoint(
    checkpoint_path: Any,
    map_location: Any,
) -> dict[str, Any]:
    """Load a plain or Lightning-wrapped checkpoint into a normalized state dict.

    Handles three checkpoint shapes that arise in this project:

    * ``pretrained.pt`` — bare ``encoder.<...>`` / ``mlm.<...>`` keys
      matching ``BERT()`` directly. Returned unchanged.
    * Lightning-wrapped pretrained — keys prefixed with ``model.``. The
      ``model.`` prefix is stripped in ``_normalize_state_dict``.
    * Multi-task finetuning checkpoint (e.g. ``contactmap.ckpt``) — BERT
      lives under ``self.bert`` of an outer wrapper; keys appear as
      ``bert.encoder.<...>`` (and possibly also ``model.bert.encoder.<...>``
      when wrapped a second time by Lightning). Sibling non-BERT modules
      such as the contact-prediction head appear at ``<head>.<...>`` and
      must be dropped before loading into ``BERT()``.

    When ANY key starts with ``bert.`` after the ``model.`` strip, the
    checkpoint is treated as multi-task wrapped: the ``bert.`` prefix is
    stripped from each matching key and any non-``bert.*`` siblings are
    discarded. This branch is a no-op for pretrained.pt (no key starts
    with ``bert.``).
    """
    import torch

    raw = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    if isinstance(raw, Mapping) and "state_dict" in raw:
        payload = raw["state_dict"]
        if not isinstance(payload, Mapping):
            raise RuntimeError(
                f"Malformed checkpoint {checkpoint_path!r}: 'state_dict' payload has "
                f"type {type(payload)}, expected a mapping"
            )
    elif isinstance(raw, Mapping):
        payload = raw
    else:
        raise RuntimeError(
            f"Unrecognized checkpoint type {type(raw)} from {checkpoint_path!r}; "
            "expected a mapping or a mapping containing 'state_dict'"
        )

    normalized = _normalize_state_dict(payload, checkpoint_path)

    if any(k.startswith("bert.") for k in normalized):
        unwrapped = {
            k.removeprefix("bert."): v
            for k, v in normalized.items()
            if k.startswith("bert.")
        }
        if not unwrapped:
            raise RuntimeError(
                f"Malformed checkpoint {checkpoint_path!r}: detected 'bert.' "
                f"prefix but filtering left zero parameters"
            )
        normalized = unwrapped

    return normalized
