"""Decoder-only autoregressive Transformer with manual multi-head self-attention."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.config import ModelConfig


class TokenEmbedding(nn.Module):
    """Maps integer token IDs to dense d_model vectors scaled by sqrt(d_model)."""

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        if vocab_size < 4:
            raise ValueError(f"vocab_size must be >= 4, got {vocab_size}")
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.scale = math.sqrt(d_model)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids (batch, seq_len), got shape {tuple(input_ids.shape)}")
        return self.embedding(input_ids) * self.scale


class PositionalEncoding(nn.Module):
    """Deterministic sinusoidal positional encoding added to token embeddings."""

    def __init__(self, d_model: int, max_seq_len: int) -> None:
        super().__init__()
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        pe = torch.zeros(max_seq_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_seq_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Register as non-trainable buffer (1, max_seq_len, d_model)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor (batch, seq_len, d_model), got {tuple(x.shape)}")
        seq_len = x.size(1)
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds maximum sequence length {self.max_seq_len}"
            )
        return x + self.pe[:, :seq_len, :]


class ManualMultiHeadAttention(nn.Module):
    """Manual multi-head causal self-attention using explicit Q, K, V tensor operations.

    Does NOT use nn.MultiheadAttention or F.scaled_dot_product_attention.
    """

    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.max_seq_len = max_seq_len
        self.scale = math.sqrt(self.d_head)

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Strict causal mask: upper triangle (j > i) is True (masked out)
        mask = torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=True)

    def split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = tensor.shape
        if d_model != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got {d_model}")
        # (B, T, d_model) -> (B, T, n_heads, d_head) -> (B, n_heads, T, d_head)
        return tensor.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)

    def combine_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, n_heads, seq_len, d_head = tensor.shape
        if n_heads != self.n_heads or d_head != self.d_head:
            raise ValueError(
                f"Expected head dims ({self.n_heads}, {self.d_head}), got ({n_heads}, {d_head})"
            )
        # (B, n_heads, T, d_head) -> (B, T, n_heads, d_head) -> (B, T, d_model)
        return tensor.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input tensor (B, T, d_model), got {tuple(x.shape)}")
        batch_size, seq_len, d_model = x.shape
        if d_model != self.d_model:
            raise ValueError(f"Expected d_model={self.d_model}, got {d_model}")
        if seq_len > self.max_seq_len:
            raise ValueError(f"seq_len ({seq_len}) exceeds max_seq_len ({self.max_seq_len})")

        # 1. Project inputs into Query, Key, Value spaces: Q = XWq, K = XWk, V = XWv
        q_proj = self.w_q(x)
        k_proj = self.w_k(x)
        v_proj = self.w_v(x)

        # 2. Split across attention heads
        q = self.split_heads(q_proj)  # (B, H, T, d_k)
        k = self.split_heads(k_proj)  # (B, H, T, d_k)
        v = self.split_heads(v_proj)  # (B, H, T, d_k)

        # 3. Scaled dot-product scores: (Q K^T) / sqrt(d_k)
        raw_scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale  # (B, H, T, T)

        # 4. Apply strict causal mask M (future tokens j > i receive -inf)
        step_mask = self.causal_mask[:seq_len, :seq_len]  # (T, T)
        masked_scores = raw_scores.masked_fill(step_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        # 5. Softmax over keys dimension -> exact 0.0 probability for future tokens
        attn_probs = F.softmax(masked_scores, dim=-1)  # (B, H, T, T)

        # Apply dropout only during training, keep exact un-dropped probs for inspection
        attn_applied = self.attn_dropout(attn_probs)

        # 6. Weighted sum of Values
        context = torch.matmul(attn_applied, v)  # (B, H, T, d_head)

        # 7. Concatenate heads and project output
        concat = self.combine_heads(context)  # (B, T, d_model)
        output = self.resid_dropout(self.w_o(concat))

        if not return_attention:
            return output, None

        details = {
            "weights": attn_probs.detach(),
            "raw_scores": raw_scores.detach(),
            "causal_mask": step_mask.detach(),
            "q": q.detach(),
            "k": k.detach(),
            "v": v.detach(),
        }
        return output, details


class FeedForwardNetwork(nn.Module):
    """Position-wise Feed-Forward Network with GELU activation."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.activation = nn.GELU()
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor (B, T, d_model), got {tuple(x.shape)}")
        hidden = self.dropout1(self.activation(self.fc1(x)))
        return self.dropout2(self.fc2(hidden))


class TransformerBlock(nn.Module):
    """Pre-LayerNorm decoder Transformer block with causal self-attention and FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        max_seq_len: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = ManualMultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            max_seq_len=max_seq_len,
            dropout=dropout,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForwardNetwork(d_model=d_model, d_ff=d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        # Pre-LayerNorm + Self-Attention + Residual
        attn_out, attn_details = self.attn(self.ln1(x), return_attention=return_attention)
        x = x + attn_out

        # Pre-LayerNorm + FFN + Residual
        x = x + self.ffn(self.ln2(x))
        return x, attn_details


class TransformerLanguageModel(nn.Module):
    """Complete decoder-only autoregressive Transformer language model."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config

        self.token_embedding = TokenEmbedding(config.vocab_size, config.d_model)
        self.positional_encoding = PositionalEncoding(config.d_model, config.max_seq_len)
        self.embed_dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    max_seq_len=config.max_seq_len,
                    dropout=config.dropout,
                )
                for _ in range(config.n_layers)
            ]
        )

        self.final_ln = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Dict[str, object]:
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids (B, T), got {tuple(input_ids.shape)}")
        batch_size, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Input sequence length {seq_len} exceeds max_seq_len {self.config.max_seq_len}."
            )

        x = self.token_embedding(input_ids)
        x = self.positional_encoding(x)
        x = self.embed_dropout(x)

        attentions: List[Dict[str, torch.Tensor]] = []
        for block in self.blocks:
            x, attn_details = block(x, return_attention=return_attention)
            if return_attention and attn_details is not None:
                attentions.append(attn_details)

        x = self.final_ln(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            if targets.shape != (batch_size, seq_len):
                raise ValueError(
                    f"Expected targets shape {(batch_size, seq_len)}, got {tuple(targets.shape)}"
                )
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
            )

        return {
            "logits": logits,
            "loss": loss,
            "attentions": attentions if return_attention else None,
        }

    def count_parameters(self) -> Dict[str, object]:
        """Return exact parameter counts from the live PyTorch model."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)

        def module_params(mod: nn.Module) -> int:
            return sum(p.numel() for p in mod.parameters())

        breakdown = [
            {
                "name": "Token Embedding",
                "parameters": module_params(self.token_embedding),
                "shape": f"({self.config.vocab_size}, {self.config.d_model})",
            },
            {
                "name": "Positional Encoding",
                "parameters": 0,
                "shape": f"(1, {self.config.max_seq_len}, {self.config.d_model}) [buffer]",
            },
        ]
        for idx, block in enumerate(self.blocks):
            breakdown.append(
                {
                    "name": f"Transformer Block {idx + 1}",
                    "parameters": module_params(block),
                    "details": {
                        "ln1": module_params(block.ln1),
                        "attention": module_params(block.attn),
                        "ln2": module_params(block.ln2),
                        "ffn": module_params(block.ffn),
                    },
                }
            )
        breakdown.append(
            {
                "name": "Final LayerNorm",
                "parameters": module_params(self.final_ln),
                "shape": f"({self.config.d_model},)",
            }
        )
        breakdown.append(
            {
                "name": "Linear LM Head",
                "parameters": module_params(self.lm_head),
                "shape": f"({self.config.d_model}, {self.config.vocab_size})",
            }
        )

        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "non_trainable_parameters": total - trainable,
            "breakdown": breakdown,
        }

    def get_architecture_details(self) -> Dict[str, object]:
        """Return structured architectural metadata directly reflecting PyTorch layers."""
        param_summary = self.count_parameters()
        cfg = self.config
        components = [
            {
                "id": "token_embedding",
                "name": "Token Embedding",
                "stage": 1,
                "input_shape": "(B, T)",
                "output_shape": f"(B, T, {cfg.d_model})",
                "parameters": sum(p.numel() for p in self.token_embedding.parameters()),
                "equation": "E(x) = W_E[x] * sqrt(d_model)",
                "implementation": "nn.Embedding(vocab_size, d_model) scaled by sqrt(d_model)",
                "explanation": "Converts discrete integer token IDs into dense continuous vectors so similar words can share geometric structure.",
            },
            {
                "id": "positional_encoding",
                "name": "Sinusoidal Positional Encoding",
                "stage": 2,
                "input_shape": f"(B, T, {cfg.d_model})",
                "output_shape": f"(B, T, {cfg.d_model})",
                "parameters": 0,
                "equation": "PE(pos, 2i) = sin(pos / 10000^(2i/d_model)), PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))",
                "implementation": f"Deterministic float32 buffer of shape (1, {cfg.max_seq_len}, {cfg.d_model})",
                "explanation": "Injects sequence order into token embeddings because self-attention is otherwise permutation-equivariant.",
            },
        ]

        for idx, block in enumerate(self.blocks):
            block_num = idx + 1
            components.append(
                {
                    "id": f"block_{block_num}_ln1",
                    "name": f"Block {block_num}: Pre-LayerNorm (Attn)",
                    "stage": 3 + idx * 5,
                    "block": block_num,
                    "input_shape": f"(B, T, {cfg.d_model})",
                    "output_shape": f"(B, T, {cfg.d_model})",
                    "parameters": sum(p.numel() for p in block.ln1.parameters()),
                    "equation": "y = ((x - mu) / sqrt(sigma^2 + eps)) * gamma + beta",
                    "implementation": f"nn.LayerNorm({cfg.d_model}) applied before attention",
                    "explanation": "Normalizes feature distributions per token before attention to stabilize gradient flow.",
                }
            )
            components.append(
                {
                    "id": f"block_{block_num}_mha",
                    "name": f"Block {block_num}: Manual Multi-Head Self-Attention",
                    "stage": 4 + idx * 5,
                    "block": block_num,
                    "input_shape": f"(B, T, {cfg.d_model})",
                    "output_shape": f"(B, T, {cfg.d_model})",
                    "parameters": sum(p.numel() for p in block.attn.parameters()),
                    "equation": "Attn(Q, K, V) = softmax((Q K^T / sqrt(d_k)) + M_causal) V",
                    "implementation": f"{cfg.n_heads} heads x {cfg.d_head} dims/head with explicit W_q, W_k, W_v, W_o and upper-triangular -inf causal mask",
                    "explanation": "Allows each token to gather contextual information strictly from itself and earlier tokens across parallel representation subspaces.",
                }
            )
            components.append(
                {
                    "id": f"block_{block_num}_res1",
                    "name": f"Block {block_num}: Residual Connection (Attn)",
                    "stage": 5 + idx * 5,
                    "block": block_num,
                    "input_shape": f"(B, T, {cfg.d_model})",
                    "output_shape": f"(B, T, {cfg.d_model})",
                    "parameters": 0,
                    "equation": "x_mid = x + Attention(LayerNorm(x))",
                    "implementation": "Element-wise skip addition",
                    "explanation": "Preserves an unimpeded gradient highway and lets attention compute additive refinements.",
                }
            )
            components.append(
                {
                    "id": f"block_{block_num}_ffn",
                    "name": f"Block {block_num}: Pre-LN + Feed-Forward Network (GELU)",
                    "stage": 6 + idx * 5,
                    "block": block_num,
                    "input_shape": f"(B, T, {cfg.d_model})",
                    "output_shape": f"(B, T, {cfg.d_model})",
                    "parameters": sum(p.numel() for p in block.ln2.parameters()) + sum(p.numel() for p in block.ffn.parameters()),
                    "equation": "FFN(x) = W_2(GELU(W_1(LayerNorm(x)) + b_1)) + b_2",
                    "implementation": f"Linear({cfg.d_model}->{cfg.d_ff}) -> GELU -> Linear({cfg.d_ff}->{cfg.d_model})",
                    "explanation": "Transforms each token's contextualized vector independently through a higher-dimensional non-linear feature space.",
                }
            )
            components.append(
                {
                    "id": f"block_{block_num}_res2",
                    "name": f"Block {block_num}: Residual Connection (FFN)",
                    "stage": 7 + idx * 5,
                    "block": block_num,
                    "input_shape": f"(B, T, {cfg.d_model})",
                    "output_shape": f"(B, T, {cfg.d_model})",
                    "parameters": 0,
                    "equation": "x_out = x_mid + FFN(LayerNorm(x_mid))",
                    "implementation": "Element-wise skip addition",
                    "explanation": "Combines the pre-FFN representation with the non-linear transformation output.",
                }
            )

        components.append(
            {
                "id": "final_ln",
                "name": "Final Layer Normalization",
                "stage": 13,
                "input_shape": f"(B, T, {cfg.d_model})",
                "output_shape": f"(B, T, {cfg.d_model})",
                "parameters": sum(p.numel() for p in self.final_ln.parameters()),
                "equation": "h_norm = LayerNorm(h_final)",
                "implementation": f"nn.LayerNorm({cfg.d_model})",
                "explanation": "Standardizes the final Pre-LN Transformer output before projecting onto the vocabulary.",
            }
        )
        components.append(
            {
                "id": "lm_head",
                "name": "Linear Language Modeling Head + Softmax",
                "stage": 14,
                "input_shape": f"(B, T, {cfg.d_model})",
                "output_shape": f"(B, T, {cfg.vocab_size})",
                "parameters": sum(p.numel() for p in self.lm_head.parameters()),
                "equation": "logits = h_norm W_lm, P(token_t+1 | context) = softmax(logits_t)",
                "implementation": f"nn.Linear({cfg.d_model}, {cfg.vocab_size}, bias=False)",
                "explanation": "Maps each hidden state to raw unnormalized scores (logits) across every token in the vocabulary.",
            }
        )

        return {
            "config": cfg.to_dict(),
            "parameter_summary": param_summary,
            "components": components,
        }
