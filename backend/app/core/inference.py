"""Next-token prediction, autoregressive generation, and real attention weight extraction."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from app.config import get_device
from app.core.storage import load_experiment_bundle
from app.core.tokenizer import RegexTokenizer
from app.core.transformer import TransformerLanguageModel


def _prepare_context_ids(
    prompt: str,
    tokenizer: RegexTokenizer,
    max_seq_len: int,
) -> Tuple[List[int], bool]:
    token_ids = tokenizer.encode(prompt)
    if not token_ids:
        token_ids = [tokenizer.bos_id]
    truncated = len(token_ids) > max_seq_len
    if truncated:
        token_ids = token_ids[-max_seq_len:]
    return token_ids, truncated


def filter_and_sample_logits(
    logits: torch.Tensor,
    strategy: str = "greedy",
    temperature: float = 1.0,
    top_k: int = 10,
    generator: Optional[torch.Generator] = None,
) -> Tuple[int, torch.Tensor, torch.Tensor]:
    """Compute raw probs, temperature/top-k filtered probs, and sample or select next token ID."""
    if logits.ndim != 1:
        raise ValueError(f"Expected 1D logits vector (vocab_size,), got {tuple(logits.shape)}")

    raw_probs = F.softmax(logits, dim=-1)
    vocab_size = logits.size(0)
    k = max(1, min(int(top_k), vocab_size))

    if strategy == "greedy":
        chosen_id = int(torch.argmax(raw_probs).item())
        return chosen_id, raw_probs, raw_probs

    temp = max(0.1, min(float(temperature), 2.0))
    scaled_logits = logits / temp

    if k < vocab_size:
        top_vals, _ = torch.topk(scaled_logits, k=k)
        cutoff = top_vals[-1]
        filtered_logits = torch.where(
            scaled_logits >= cutoff,
            scaled_logits,
            torch.full_like(scaled_logits, float("-inf")),
        )
    else:
        filtered_logits = scaled_logits

    sampling_probs = F.softmax(filtered_logits, dim=-1)
    chosen_id = int(torch.multinomial(sampling_probs, num_samples=1, generator=generator).item())
    return chosen_id, raw_probs, sampling_probs


def predict_next_token_from_model(
    model: TransformerLanguageModel,
    tokenizer: RegexTokenizer,
    prompt: str,
    strategy: str = "greedy",
    temperature: float = 1.0,
    top_k: int = 10,
    seed: Optional[int] = None,
) -> Dict[str, object]:
    """Run actual Transformer forward pass to predict next-token candidates and probabilities."""
    device = next(model.parameters()).device
    context_ids, truncated = _prepare_context_ids(prompt, tokenizer, model.config.max_seq_len)
    input_tensor = torch.tensor([context_ids], dtype=torch.long, device=device)

    model.eval()
    with torch.no_grad():
        out = model(input_tensor)
        last_logits = out["logits"][0, -1, :]  # (vocab_size,)

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device.type)
        generator.manual_seed(seed)

    selected_id, raw_probs, sampling_probs = filter_and_sample_logits(
        logits=last_logits,
        strategy=strategy,
        temperature=temperature,
        top_k=top_k,
        generator=generator,
    )

    k_display = max(1, min(int(top_k), model.config.vocab_size))
    sorted_probs, sorted_ids = torch.sort(sampling_probs, descending=True)
    candidates: List[dict] = []
    for rank in range(k_display):
        tid = int(sorted_ids[rank].item())
        candidates.append(
            {
                "rank": rank + 1,
                "token_id": tid,
                "token": tokenizer.id_to_token.get(tid, "<unk>"),
                "raw_logit": round(float(last_logits[tid].item()), 6),
                "probability": round(float(raw_probs[tid].item()), 6),
                "sampling_probability": round(float(sorted_probs[rank].item()), 6),
            }
        )

    selected_token = tokenizer.id_to_token.get(selected_id, "<unk>")
    appended_ids = context_ids + [selected_id]
    return {
        "prompt": prompt,
        "context_tokens": [tokenizer.id_to_token.get(i, "<unk>") for i in context_ids],
        "context_ids": context_ids,
        "truncated": truncated,
        "strategy": strategy,
        "temperature": temperature,
        "top_k": k_display,
        "selected_token": selected_token,
        "selected_token_id": selected_id,
        "selected_probability": round(float(raw_probs[selected_id].item()), 6),
        "appended_text": tokenizer.decode(appended_ids, skip_special_tokens=True),
        "candidates": candidates,
    }


def generate_text_from_model(
    model: TransformerLanguageModel,
    tokenizer: RegexTokenizer,
    prompt: str,
    max_new_tokens: int = 24,
    strategy: str = "sampling",
    temperature: float = 0.8,
    top_k: int = 10,
    seed: Optional[int] = None,
) -> Dict[str, object]:
    """Autoregressively generate tokens while recording a detailed step-by-step trace."""
    device = next(model.parameters()).device
    initial_ids, truncated = _prepare_context_ids(prompt, tokenizer, model.config.max_seq_len)
    working_ids = list(initial_ids)
    generated_ids: List[int] = []
    trace: List[dict] = []

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device.type)
        generator.manual_seed(seed)

    model.eval()
    overall_start = time.perf_counter()

    with torch.no_grad():
        for step in range(1, max(1, max_new_tokens) + 1):
            step_start = time.perf_counter()
            window_ids = working_ids[-model.config.max_seq_len :]
            input_tensor = torch.tensor([window_ids], dtype=torch.long, device=device)

            out = model(input_tensor)
            last_logits = out["logits"][0, -1, :]

            selected_id, raw_probs, sampling_probs = filter_and_sample_logits(
                logits=last_logits,
                strategy=strategy,
                temperature=temperature,
                top_k=top_k,
                generator=generator,
            )

            top_vals, top_idx = torch.topk(
                sampling_probs,
                k=min(5, model.config.vocab_size),
            )
            alternatives = [
                {
                    "token_id": int(top_idx[i].item()),
                    "token": tokenizer.id_to_token.get(int(top_idx[i].item()), "<unk>"),
                    "probability": round(float(raw_probs[int(top_idx[i].item())].item()), 6),
                    "sampling_probability": round(float(top_vals[i].item()), 6),
                    "raw_logit": round(float(last_logits[int(top_idx[i].item())].item()), 4),
                }
                for i in range(top_idx.size(0))
            ]

            selected_token = tokenizer.id_to_token.get(selected_id, "<unk>")
            working_ids.append(selected_id)
            generated_ids.append(selected_id)

            step_ms = round((time.perf_counter() - step_start) * 1000.0, 3)
            trace.append(
                {
                    "step": step,
                    "context_tokens": [tokenizer.id_to_token.get(i, "<unk>") for i in window_ids],
                    "window_length": len(window_ids),
                    "selected_token": selected_token,
                    "selected_token_id": selected_id,
                    "selected_probability": round(float(raw_probs[selected_id].item()), 6),
                    "candidates": alternatives,
                    "duration_ms": step_ms,
                }
            )

            if selected_id == tokenizer.eos_id:
                break

    total_ms = round((time.perf_counter() - overall_start) * 1000.0, 3)
    return {
        "prompt": prompt,
        "prompt_tokens": [tokenizer.id_to_token.get(i, "<unk>") for i in initial_ids],
        "prompt_truncated": truncated,
        "generated_tokens": [tokenizer.id_to_token.get(i, "<unk>") for i in generated_ids],
        "generated_text": tokenizer.decode(generated_ids, skip_special_tokens=True),
        "full_text": tokenizer.decode(working_ids, skip_special_tokens=True),
        "strategy": strategy,
        "temperature": temperature,
        "top_k": top_k,
        "max_seq_len": model.config.max_seq_len,
        "total_duration_ms": total_ms,
        "trace": trace,
    }


def extract_attention_from_model(
    model: TransformerLanguageModel,
    tokenizer: RegexTokenizer,
    prompt: str,
) -> Dict[str, object]:
    """Extract actual per-block, per-head, and head-averaged attention weights + causal mask."""
    device = next(model.parameters()).device
    context_ids, truncated = _prepare_context_ids(prompt, tokenizer, model.config.max_seq_len)
    tokens = [tokenizer.id_to_token.get(i, "<unk>") for i in context_ids]
    input_tensor = torch.tensor([context_ids], dtype=torch.long, device=device)

    model.eval()
    with torch.no_grad():
        out = model(input_tensor, return_attention=True)

    raw_attentions = out["attentions"] or []
    seq_len = len(context_ids)
    blocks_payload: List[dict] = []

    for block_idx, attn_info in enumerate(raw_attentions):
        weights = attn_info["weights"][0]  # (n_heads, T, T)
        raw_scores = attn_info["raw_scores"][0]  # (n_heads, T, T)
        causal_mask = attn_info["causal_mask"]  # (T, T) bool
        q = attn_info["q"][0]  # (n_heads, T, d_head)
        k = attn_info["k"][0]
        v = attn_info["v"][0]

        avg_weights = weights.mean(dim=0)  # (T, T)

        heads_payload = []
        for head_idx in range(weights.size(0)):
            head_w = weights[head_idx]
            head_s = raw_scores[head_idx]
            heads_payload.append(
                {
                    "head": head_idx,
                    "weights": [[round(float(val), 6) for val in row] for row in head_w.tolist()],
                    "raw_scores": [[round(float(val), 4) for val in row] for row in head_s.tolist()],
                    "q_norms": [round(float(val), 4) for val in torch.norm(q[head_idx], dim=-1).tolist()],
                    "k_norms": [round(float(val), 4) for val in torch.norm(k[head_idx], dim=-1).tolist()],
                    "v_norms": [round(float(val), 4) for val in torch.norm(v[head_idx], dim=-1).tolist()],
                }
            )

        blocks_payload.append(
            {
                "block": block_idx,
                "average_weights": [[round(float(val), 6) for val in row] for row in avg_weights.tolist()],
                "causal_mask": [[bool(cell) for cell in row] for row in causal_mask.tolist()],
                "heads": heads_payload,
            }
        )

    return {
        "prompt": prompt,
        "tokens": tokens,
        "token_ids": context_ids,
        "seq_len": seq_len,
        "max_seq_len": model.config.max_seq_len,
        "truncated": truncated,
        "n_blocks": len(blocks_payload),
        "n_heads": model.config.n_heads,
        "d_head": model.config.d_head,
        "blocks": blocks_payload,
    }


def predict_next_token_for_experiment(
    prompt: str,
    experiment_id: Optional[str] = None,
    strategy: str = "greedy",
    temperature: float = 1.0,
    top_k: int = 10,
    base_dir: Optional[Path] = None,
) -> Dict[str, object]:
    resolved_id, model, tokenizer, _, _ = load_experiment_bundle(
        experiment_id=experiment_id,
        prefer_best=True,
        base_dir=base_dir,
    )
    res = predict_next_token_from_model(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        strategy=strategy,
        temperature=temperature,
        top_k=top_k,
    )
    res["experiment_id"] = resolved_id
    return res


def generate_text_for_experiment(
    prompt: str,
    experiment_id: Optional[str] = None,
    max_new_tokens: int = 24,
    strategy: str = "sampling",
    temperature: float = 0.8,
    top_k: int = 10,
    base_dir: Optional[Path] = None,
) -> Dict[str, object]:
    resolved_id, model, tokenizer, _, _ = load_experiment_bundle(
        experiment_id=experiment_id,
        prefer_best=True,
        base_dir=base_dir,
    )
    res = generate_text_from_model(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        strategy=strategy,
        temperature=temperature,
        top_k=top_k,
    )
    res["experiment_id"] = resolved_id
    return res


def visualize_attention_for_experiment(
    prompt: str,
    experiment_id: Optional[str] = None,
    base_dir: Optional[Path] = None,
) -> Dict[str, object]:
    resolved_id, model, tokenizer, _, _ = load_experiment_bundle(
        experiment_id=experiment_id,
        prefer_best=True,
        base_dir=base_dir,
    )
    res = extract_attention_from_model(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
    )
    res["experiment_id"] = resolved_id
    return res
