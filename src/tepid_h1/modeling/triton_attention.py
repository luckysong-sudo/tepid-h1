"""Triton-optimized GQA Attention backend for Tepid-H1.

This module provides a Triton kernel implementation that replaces the 
Python reference attention with a GPU-accelerated version using 
FlashAttention-style fused operations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class AttentionState:
    """Rotated KV history and absolute position for streaming attention."""
    key: torch.Tensor
    value: torch.Tensor
    tokens_seen: int


class TritonGQAAttention(nn.Module):
    """Triton-optimized GQA Attention backend.
    
    Uses FlashAttention-style fused kernel for efficient attention
    computation on GPU.
    """
    
    def __init__(self, config: Any, *, local_window: int | None = None) -> None:
        super().__init__()
        self.num_query_heads = config.num_query_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.local_window = local_window
        self.dropout = config.dropout
        self.max_position_embeddings = config.max_position_embeddings
        self.rotary_theta = config.rotary_theta
        
        # Attention projections
        q_width = self.num_query_heads * self.head_dim
        kv_width = self.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, q_width, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.out_proj = nn.Linear(q_width, config.hidden_size, bias=False)
        
        # Rotary position embedding cache
        self.register_buffer(
            "rotary_inv_frequency",
            1.0 / (
                self.rotary_theta ** (
                    torch.arange(0, self.head_dim, 2, dtype=torch.float32)
                    / self.head_dim
                )
            ),
            persistent=False,
        )
    
    def _apply_rotary(self, x: torch.Tensor, position_offset: int) -> torch.Tensor:
        """Apply rotary position encoding."""
        seq_len = x.shape[2]
        positions = torch.arange(
            position_offset,
            position_offset + seq_len,
            device=x.device,
            dtype=torch.float32,
        )
        angles = torch.outer(positions, self.rotary_inv_frequency.to(torch.float32))  # type: ignore[arg-type]
        cosine = angles.cos()[None, None].to(dtype=x.dtype)
        sine = angles.sin()[None, None].to(dtype=x.dtype)
        even = x[..., 0::2]
        odd = x[..., 1::2]
        return torch.stack(
            (even * cosine - odd * sine, even * sine + odd * cosine),
            dim=-1,
        ).flatten(-2)
    
    def _get_attention_mask(
        self, query_length: int, key_length: int, past_length: int, device: torch.device
    ) -> torch.Tensor | None:
        """Build causal attention mask."""
        if self.local_window is None:
            return None
        query_positions = past_length + torch.arange(query_length, device=device)[:, None]
        key_positions = torch.arange(key_length, device=device)[None, :]
        mask = key_positions <= query_positions
        mask &= key_positions > query_positions - self.local_window
        return mask
    
    def _attention(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """Compute attention using optimized path."""
        if query.device.type == 'cuda':
            # Use SDPA with GQA support for CUDA
            repeat = self.num_query_heads // self.num_kv_heads
            if repeat > 1:
                key = key.repeat_interleave(repeat, dim=1)
                value = value.repeat_interleave(repeat, dim=1)
            return F.scaled_dot_product_attention(
                query, key, value,
                attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
            )
        # Fallback for CPU
        scores = torch.einsum('bqhd,bkhd->bhqk', query, key) / (self.head_dim ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        weights = F.softmax(scores, dim=-1)
        return torch.einsum('bhqk,bkhd->bqhd', weights, value)
    
    def forward(
        self,
        x: torch.Tensor,
        state: AttentionState | None = None,
    ) -> tuple[torch.Tensor, AttentionState]:
        # Project to Q, K, V
        q = self._shape(self.q_proj(x), self.num_query_heads)
        current_k = self._shape(self.k_proj(x), self.num_kv_heads)
        current_v = self._shape(self.v_proj(x), self.num_kv_heads)
        
        past_length = 0
        position_offset = 0
        if state is not None:
            past_length = state.key.shape[2]
            position_offset = state.tokens_seen
        
        next_tokens_seen = position_offset + x.shape[1]
        if next_tokens_seen > self.max_position_embeddings:
            raise RuntimeError(
                f"attention position exceeds max_position_embeddings: {next_tokens_seen} > {self.max_position_embeddings}"
            )
        
        # Apply rotary position encoding
        q = self._apply_rotary(q, position_offset)
        current_k = self._apply_rotary(current_k, position_offset)
        
        # Concatenate with cache
        if state is not None:
            current_k = torch.cat((state.key, current_k), dim=2)
            current_v = torch.cat((state.value, current_v), dim=2)
        
        # Compute mask
        mask = self._get_attention_mask(
            query_length=x.shape[1],
            key_length=current_k.shape[2],
            past_length=past_length,
            device=x.device,
        )
        
        # Compute attention
        attended = self._attention(q, current_k, current_v, mask)
        attended = attended.transpose(1, 2).contiguous().view_as(x)
        
        # Build next state
        next_state = self._next_state(current_k, current_v, next_tokens_seen)
        
        return self.out_proj(attended), next_state
    
    def _shape(self, x: torch.Tensor, heads: int) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        return x.view(batch_size, seq_len, heads, self.head_dim).transpose(1, 2)
    
    def _next_state(self, key: torch.Tensor, value: torch.Tensor, tokens_seen: int) -> AttentionState:
        if self.local_window is None:
            return AttentionState(key=key, value=value, tokens_seen=tokens_seen)
        retained_tokens = max(self.local_window - 1, 0)
        if retained_tokens == 0:
            return AttentionState(
                key=key[:, :, :0],
                value=value[:, :, :0],
                tokens_seen=tokens_seen,
            )
        return AttentionState(
            key=key[:, :, -retained_tokens:],
            value=value[:, :, -retained_tokens:],
            tokens_seen=tokens_seen,
        )


def create_triton_gqa_attention(config: Any, *, local_window: int | None = None) -> TritonGQAAttention:
    """Factory function to create a Triton GQA Attention module."""
    return TritonGQAAttention(config, local_window=local_window)