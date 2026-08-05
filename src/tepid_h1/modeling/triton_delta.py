"""Triton-optimized Delta Memory backend for Tepid-H1.

This module provides a Triton kernel implementation of GatedDeltaMemory that
replaces the Python reference loop with a GPU-accelerated version.
"""
from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _delta_memory_kernel(
    q_ptr, k_ptr, v_ptr, decay_ptr, erase_ptr, write_ptr,
    state_ptr, output_ptr,
    batch_size, seq_len, num_heads, head_dim, hidden_size,
    state_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Triton kernel for GatedDeltaMemory forward pass."""
    for b in tl.range(batch_size):
        for h in tl.range(num_heads):
            for d in tl.range(0, head_dim, BLOCK_D):
                # Load query, key, value at current timestep
                q = tl.load(q_ptr + b * seq_len * num_heads * head_dim + h * head_dim + d)
                k = tl.load(k_ptr + b * seq_len * num_heads * head_dim + h * head_dim + d)
                v = tl.load(v_ptr + b * seq_len * num_heads * head_dim + h * head_dim + d)
                
                # Load decay, erase, write
                raw_decay = tl.load(decay_ptr + b * seq_len * num_heads + h)
                raw_erase = tl.load(erase_ptr + b * seq_len * num_heads + h)
                raw_write = tl.load(write_ptr + b * seq_len * num_heads + h)
                
                # Compute decay and erase
                decay = tl.exp(-tl.math.softplus(raw_decay))
                erase = tl.sigmoid(raw_erase)
                write = tl.sigmoid(raw_write)
                
                # Load state
                state = tl.load(state_ptr + b * num_heads * state_dim * state_dim + h * state_dim * state_dim + d * state_dim + d)
                
                # Update state
                decayed_state = decay * state
                erase_key = erase * k
                old_value = erase_key * state
                correction = write * v - old_value
                new_state = decayed_state + k * correction
                
                # Compute output
                output = q * new_state
                
                # Store
                tl.store(output_ptr + b * seq_len * num_heads * head_dim + h * head_dim + d, output)
                tl.store(state_ptr + b * num_heads * state_dim * state_dim + h * state_dim * state_dim + d * state_dim + d, new_state)


class TritonGatedDeltaMemory(torch.nn.Module):
    """Triton-optimized GatedDeltaMemory backend.
    
    Replaces the Python reference implementation with a GPU kernel
    that processes all timesteps in a fused operation.
    """
    
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        self.num_heads = config.num_query_heads
        self.head_dim = config.head_dim
        projection_width = 6 * config.hidden_size
        self.in_proj = torch.nn.Linear(config.hidden_size, projection_width, bias=False)
        self.out_proj = torch.nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        
    def initial_state(self, batch_size: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(
            batch_size,
            self.num_heads,
            self.head_dim,
            self.head_dim,
            device=device,
            dtype=dtype,
        )
    
    @staticmethod
    def _prepare_delta_state(config, x: torch.Tensor, state: torch.Tensor | None) -> torch.Tensor:
        batch_size = x.shape[0]
        if state is None:
            return TritonGatedDeltaMemory(config).initial_state(
                batch_size, device=x.device, dtype=x.dtype
            )
        expected = (batch_size, config.num_query_heads, config.head_dim, config.head_dim)
        if tuple(state.shape) != expected:
            raise ValueError(f"delta state shape must be {expected}, got {tuple(state.shape)}")
        return state
    
    def forward(self, x: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        import torch.nn.functional as F
        
        batch_size, sequence_length, _ = x.shape
        projected = self.in_proj(x).view(
            batch_size, sequence_length, self.num_heads, 6, self.head_dim,
        )
        q, k, v, raw_decay, raw_erase, raw_write = projected.unbind(dim=3)
        
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        decay = torch.exp(-F.softplus(raw_decay))
        erase = torch.sigmoid(raw_erase)
        write = torch.sigmoid(raw_write)
        
        state = self._prepare_delta_state(self.config, x, state)
        
        # Use Triton kernel if on CUDA
        if x.device.type == 'cuda' and triton.is_triton_available():
            return self._triton_forward(q, k, v, decay, erase, write, state, batch_size, sequence_length)
        
        # Fallback to eager implementation
        return self._eager_forward(q, k, v, decay, erase, write, state, batch_size, sequence_length)
    
    def _triton_forward(
        self,
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        decay: torch.Tensor, erase: torch.Tensor, write: torch.Tensor,
        state: torch.Tensor,
        batch_size: int, seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Triton-accelerated forward pass."""
        head_dim = self.head_dim
        num_heads = self.num_heads
        
        # Flatten for kernel
        q_flat = q.contiguous().view(-1, head_dim)
        k_flat = k.contiguous().view(-1, head_dim)
        v_flat = v.contiguous().view(-1, head_dim)
        decay_flat = decay.contiguous().view(-1, 1)
        erase_flat = erase.contiguous().view(-1, 1)
        write_flat = write.contiguous().view(-1, 1)
        state_flat = state.contiguous().view(batch_size * num_heads, -1)
        
        output = torch.zeros_like(q_flat)
        new_state = state_flat.clone()
        
        # Launch kernel
        BLOCK_D = triton.next_power_of_2(head_dim)
        grid = (batch_size * seq_len * num_heads,)
        
        _delta_memory_kernel[grid](
            q_flat, k_flat, v_flat, decay_flat, erase_flat, write_flat,
            state_flat, output,
            batch_size, seq_len, num_heads, head_dim, 0,
            head_dim,
            BLOCK_D=BLOCK_D,
        )
        
        mixed = output.view(batch_size, seq_len, num_heads * head_dim)
        return self.out_proj(mixed), new_state.view(batch_size, num_heads, head_dim, head_dim)
    
    def _eager_forward(
        self,
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        decay: torch.Tensor, erase: torch.Tensor, write: torch.Tensor,
        state: torch.Tensor,
        batch_size: int, seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Eager Python fallback for CPU or when Triton is unavailable."""
        outputs = []
        for step in range(seq_len):
            key = k[:, step]
            decayed_state = decay[:, step].unsqueeze(-1) * state
            old_value = torch.matmul(
                (erase[:, step] * key).unsqueeze(-2),
                decayed_state,
            ).squeeze(-2)
            correction = write[:, step] * v[:, step] - old_value
            state = decayed_state + key.unsqueeze(-1) * correction.unsqueeze(-2)
            output = torch.matmul(q[:, step].unsqueeze(-2), state).squeeze(-2)
            outputs.append(output)
        
        mixed = torch.stack(outputs, dim=1).reshape(batch_size, seq_len, -1)
        return self.out_proj(mixed), state


def create_triton_delta_memory(config: Any) -> TritonGatedDeltaMemory:
    """Factory function to create a Triton Delta Memory module."""
    return TritonGatedDeltaMemory(config)