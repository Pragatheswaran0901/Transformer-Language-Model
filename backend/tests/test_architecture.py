"""Automated tests for Transformer architecture, manual attention, and causal isolation."""

import pytest
import torch

from app.config import ModelConfig
from app.core.transformer import ManualMultiHeadAttention, TransformerBlock, TransformerLanguageModel


def test_exact_architecture_dimensions_and_forward_pass():
    cfg = ModelConfig(vocab_size=64)
    assert cfg.d_model == 128
    assert cfg.n_heads == 4
    assert cfg.d_head == 32
    assert cfg.n_layers == 2
    assert cfg.d_ff == 512
    assert cfg.max_seq_len == 32

    model = TransformerLanguageModel(cfg)
    model.eval()
    x = torch.randint(0, 64, (2, 12))
    targets = torch.randint(0, 64, (2, 12))

    out = model(x, targets=targets, return_attention=True)
    assert out["logits"].shape == (2, 12, 64)
    assert out["loss"] is not None and out["loss"].ndim == 0
    assert len(out["attentions"]) == 2
    assert out["attentions"][0]["weights"].shape == (2, 4, 12, 12)


def test_head_splitting_and_combining_roundtrip():
    mha = ManualMultiHeadAttention(d_model=128, n_heads=4, max_seq_len=32, dropout=0.0)
    x = torch.randn(3, 10, 128)
    split = mha.split_heads(x)
    assert split.shape == (3, 4, 10, 32)
    recombined = mha.combine_heads(split)
    assert torch.allclose(x, recombined)


def test_causal_masking_and_future_token_isolation():
    cfg = ModelConfig(vocab_size=50, dropout=0.0)
    model = TransformerLanguageModel(cfg)
    model.eval()

    seq_a = torch.tensor([[4, 7, 12, 19, 25, 31]])
    seq_b = torch.tensor([[4, 7, 12, 40, 41, 42]])  # Future tokens at index >= 3 changed

    with torch.no_grad():
        out_a = model(seq_a, return_attention=True)
        out_b = model(seq_b, return_attention=True)

    # Logits for positions 0, 1, 2 must be identical because future tokens are strictly masked
    assert torch.allclose(out_a["logits"][:, :3, :], out_b["logits"][:, :3, :], atol=1e-6)
    # Position 3+ should differ
    assert not torch.allclose(out_a["logits"][:, 3:, :], out_b["logits"][:, 3:, :])

    # Upper triangle of attention weights must be strictly zero
    for block_attn in out_a["attentions"]:
        weights = block_attn["weights"][0]  # (4, 6, 6)
        upper = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
        assert torch.all(weights[:, upper] == 0.0)


def test_residual_connection_and_seq_len_validation():
    block = TransformerBlock(d_model=128, n_heads=4, d_ff=512, max_seq_len=32, dropout=0.0)
    # Zero out output projections so residual path must equal identity
    with torch.no_grad():
        block.attn.w_o.weight.zero_()
        block.ffn.fc2.weight.zero_()
        block.ffn.fc2.bias.zero_()

    x = torch.randn(2, 6, 128)
    out, _ = block(x)
    assert torch.allclose(out, x, atol=1e-6)

    model = TransformerLanguageModel(ModelConfig(vocab_size=32))
    too_long = torch.randint(0, 32, (1, 33))
    with pytest.raises(ValueError):
        model(too_long)
