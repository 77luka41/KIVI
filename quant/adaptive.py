"""Length-dependent precision for a KIVI prefix cache using the PyTorch backend."""
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from transformers.cache_utils import DynamicCache

from .torch_pack import (
    quant_and_pack_kcache,
    quant_and_pack_vcache,
    unpack_and_dequant_kcache,
    unpack_and_dequant_vcache,
)

GROUP = 32
BITS = 2
Packed = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def adaptive_window(length: int) -> int:
    """Keep one group per 256 input tokens, capped at two groups."""
    if length < 0:
        raise ValueError("Prefix length must be nonnegative")
    return GROUP * min(length // 256, 2)


@dataclass
class PackedLayer:
    key: Optional[Packed]
    value: Optional[Packed]
    recent_key: torch.Tensor
    recent_value: torch.Tensor

    @classmethod
    def encode(cls, key, value, window):
        if key.shape != value.shape or key.ndim != 4 or key.size(-1) % GROUP:
            raise ValueError("Expected matching [batch, heads, tokens, channels] tensors")
        if window < 0:
            raise ValueError("Window must be nonnegative")
        # An incomplete group stays in FP16. Never discard prefix tokens.
        old = max(0, key.size(-2) - window) // GROUP * GROUP
        key, value = key.half(), value.half()
        packed_key = packed_value = None
        if old:
            packed_key = quant_and_pack_kcache(key[..., :old, :].contiguous(), GROUP, BITS)
            packed_value = quant_and_pack_vcache(value[..., :old, :].contiguous(), GROUP, BITS)
        return cls(packed_key, packed_value, key[..., old:, :].clone(), value[..., old:, :].clone())

    def storage_bytes(self):
        tensors = (*self.key, *self.value) if self.key is not None else ()
        return sum(t.numel() * t.element_size() for t in (*tensors, self.recent_key, self.recent_value))

    def decode(self, dtype):
        key, value = self.recent_key, self.recent_value
        if self.key is not None:
            key = torch.cat((unpack_and_dequant_kcache(*self.key, GROUP, BITS), key), dim=-2)
            value = torch.cat((unpack_and_dequant_vcache(*self.value, GROUP, BITS), value), dim=-2)
        return key.to(dtype), value.to(dtype)


class PackedPrefix:
    """A reusable compressed prefix. Each continuation gets a fresh cache."""

    def __init__(self, cache, window=None):
        self.length = cache.get_seq_length()
        self.window = adaptive_window(self.length) if window is None else window
        self.layers = [PackedLayer.encode(k, v, self.window) for k, v in cache]

    def storage_bytes(self):
        return sum(layer.storage_bytes() for layer in self.layers)

    def restore(self, dtype=torch.float32):
        cache = DynamicCache()
        for index, layer in enumerate(self.layers):
            cache.update(*layer.decode(dtype), index)
        return cache
