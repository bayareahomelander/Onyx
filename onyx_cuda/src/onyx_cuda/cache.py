"""Transformers cache state used by CUDA generation."""

from dataclasses import dataclass, field
import copy

import torch
from transformers import PreTrainedModel
from transformers.cache_utils import Cache, DynamicCache, DynamicLayer


def snapshot_cache(state):
    """Fork append/crop-only dynamic KV without copying its tensor storage.

    Only the pinned Transformers full-attention implementation is eligible:
    extend replaces tensors with concatenations and crop replaces them with
    views. Containers must be independent; reset or in-place tensor mutation
    must never be used on either branch. Other cache implementations are copied.
    """
    kv = state.past_key_values
    if (type(state) is CacheState and type(kv) is DynamicCache
            and not kv.offloading and all(type(layer) is DynamicLayer for layer in kv.layers)):
        fork = copy.copy(kv)
        fork.layers = [copy.copy(layer) for layer in kv.layers]
        forked = CacheState(fork, state.attention_mask, state.cache_position)
        forked._sync_all_ones_mask_from(state)
        return forked
    return copy.deepcopy(state)


@dataclass
class CacheState:
    past_key_values: Cache
    attention_mask: torch.Tensor
    cache_position: torch.Tensor
    _ones_mask_tensor: torch.Tensor | None = field(default=None, init=False, repr=False, compare=False)
    _ones_mask_version: int | None = field(default=None, init=False, repr=False, compare=False)

    def _clear_all_ones_mask(self) -> None:
        self._ones_mask_tensor = None
        self._ones_mask_version = None

    def _track_all_ones_mask(self, mask: torch.Tensor) -> None:
        if not mask.is_inference():
            self._ones_mask_tensor = mask
            self._ones_mask_version = mask._version
        else:
            self._clear_all_ones_mask()

    def _sync_all_ones_mask_from(self, other) -> None:
        if (
            hasattr(other, "has_unmodified_all_ones_mask")
            and other.has_unmodified_all_ones_mask()
            and self.attention_mask is other.attention_mask
        ):
            self._track_all_ones_mask(self.attention_mask)
        else:
            self._clear_all_ones_mask()

    def has_unmodified_all_ones_mask(self) -> bool:
        mask = self.attention_mask
        return (
            self._ones_mask_tensor is mask
            and self._ones_mask_version is not None
            and not mask.is_inference()
            and mask._version == self._ones_mask_version
        )

    @classmethod
    def from_prefill(cls, past_key_values: Cache, device: torch.device):
        length = past_key_values.get_seq_length()
        with torch.inference_mode(False), torch.no_grad():
            mask = torch.ones((1, length), dtype=torch.long, device=device)
        state = cls(
            past_key_values,
            mask,
            torch.arange(length, device=device),
        )
        state._track_all_ones_mask(mask)
        return state

    @property
    def length(self) -> int:
        return self.past_key_values.get_seq_length()

    @property
    def device(self) -> torch.device:
        return self.attention_mask.device

    def extend(
        self, model: PreTrainedModel, input_ids: torch.Tensor
    ) -> torch.Tensor:
        was_all_ones = self.has_unmodified_all_ones_mask()
        positions = torch.arange(
            self.length,
            self.length + input_ids.shape[1],
            device=input_ids.device,
        )
        if was_all_ones:
            with torch.inference_mode(False), torch.no_grad():
                attention_mask = torch.cat(
                    (self.attention_mask, torch.ones_like(input_ids)), dim=1
                )
            initial_mask_version = attention_mask._version
        else:
            attention_mask = torch.cat(
                (self.attention_mask, torch.ones_like(input_ids)), dim=1
            )
            initial_mask_version = None
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=self.past_key_values,
            cache_position=positions,
            use_cache=True,
        )
        self.past_key_values = output.past_key_values
        self.attention_mask = attention_mask
        if initial_mask_version is not None and attention_mask._version == initial_mask_version:
            self._track_all_ones_mask(attention_mask)
        else:
            self._clear_all_ones_mask()
        self.cache_position = torch.cat((self.cache_position, positions))
        return output.logits

    def crop(self, length: int) -> None:
        if length < 0 or length > self.length:
            raise ValueError(f"cache length must be between 0 and {self.length}")
        was_all_ones = self.has_unmodified_all_ones_mask()
        self.past_key_values.crop(length)
        if was_all_ones:
            with torch.inference_mode(False), torch.no_grad():
                self.attention_mask = self.attention_mask[:, :length]
            self._track_all_ones_mask(self.attention_mask)
        else:
            self.attention_mask = self.attention_mask[:, :length]
            self._clear_all_ones_mask()
        self.cache_position = self.cache_position[:length]
