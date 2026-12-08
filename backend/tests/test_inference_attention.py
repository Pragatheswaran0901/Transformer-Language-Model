"""Automated tests for next-token prediction, autoregressive generation, and attention extraction."""

import torch

from app.config import ModelConfig
from app.core.inference import (
    extract_attention_from_model,
    filter_and_sample_logits,
    generate_text_from_model,
    predict_next_token_from_model,
)
from app.core.tokenizer import RegexTokenizer
from app.core.transformer import TransformerLanguageModel


def _build_model_and_tokenizer():
    tok = RegexTokenizer(lowercase=True)
    tok.build_vocabulary("the silver cat watches the bright moon above the quiet garden hill.")
    model = TransformerLanguageModel(ModelConfig(vocab_size=tok.vocab_size, dropout=0.0))
    model.eval()
    return model, tok


def test_greedy_temperature_and_topk_filtering():
    logits = torch.tensor([1.0, 5.0, 3.0, 0.2, -1.0, 2.0])
    chosen_greedy, raw_probs, _ = filter_and_sample_logits(logits, strategy="greedy")
    assert chosen_greedy == 1
    assert torch.isclose(raw_probs.sum(), torch.tensor(1.0), atol=1e-5)

    chosen_topk, _, samp_probs = filter_and_sample_logits(
        logits, strategy="sampling", temperature=0.5, top_k=2, generator=torch.Generator().manual_seed(1)
    )
    assert chosen_topk in (1, 2)
    assert samp_probs[0].item() == 0.0
    assert samp_probs[3].item() == 0.0


def test_sequence_length_truncation_and_generation_trace():
    model, tok = _build_model_and_tokenizer()
    long_prompt = " ".join(["the silver cat"] * 20)  # > 32 tokens
    pred = predict_next_token_from_model(model, tok, long_prompt, strategy="greedy", top_k=5)
    assert pred["truncated"] is True
    assert len(pred["context_ids"]) == 32
    assert len(pred["candidates"]) == 5

    gen = generate_text_from_model(
        model,
        tok,
        prompt="the silver cat",
        max_new_tokens=6,
        strategy="sampling",
        temperature=0.8,
        top_k=5,
        seed=42,
    )
    assert len(gen["trace"]) >= 1
    assert len(gen["trace"]) <= 6
    assert gen["trace"][0]["step"] == 1


def test_attention_extraction_normalization_and_zero_future_weights():
    model, tok = _build_model_and_tokenizer()
    attn = extract_attention_from_model(model, tok, "the silver cat watches the moon")
    seq_len = attn["seq_len"]
    assert seq_len == 6
    assert attn["n_blocks"] == 2
    assert attn["n_heads"] == 4

    for block in attn["blocks"]:
        for head in block["heads"]:
            w = head["weights"]
            assert len(w) == seq_len
            for i in range(seq_len):
                assert len(w[i]) == seq_len
                # Row probabilities sum to 1.0
                assert abs(sum(w[i]) - 1.0) < 1e-4
                # Future tokens strictly equal 0.0
                for j in range(i + 1, seq_len):
                    assert w[i][j] == 0.0
