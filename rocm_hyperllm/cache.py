import torch
from typing import List, Tuple

class PagedKVCache:
    """
    Paged Key-Value Cache manager for continuous batching.
    Allocates non-contiguous memory blocks on AMD GPU to eliminate external fragmentation.
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        num_layers: int,
        device: torch.device,
        dtype: torch.dtype = torch.float16
    ):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks = list(range(num_blocks))

        # Shape: [num_layers, num_blocks, block_size, num_kv_heads, head_dim]
        self.k_cache = torch.zeros(
            (num_layers, num_blocks, block_size, num_kv_heads, head_dim),
            dtype=dtype,
            device=device
        )
        self.v_cache = torch.zeros(
            (num_layers, num_blocks, block_size, num_kv_heads, head_dim),
            dtype=dtype,
            device=device
        )

    def allocate_blocks(self, count: int) -> List[int]:
        if len(self.free_blocks) < count:
            raise MemoryError("AMD GPU Paged Cache Out-of-Memory: No free blocks remaining.")
        allocated = [self.free_blocks.pop() for _ in range(count)]
        return allocated

    def free(self, block_ids: List[int]):
        self.free_blocks.extend(block_ids)

    @property
    def utilization_rate(self) -> float:
        used = self.num_blocks - len(self.free_blocks)
        return round(used / self.num_blocks, 4)
