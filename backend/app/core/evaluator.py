"""Held-out test set evaluation using actual PyTorch model logits and targets."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from app.config import get_device
from app.core.dataset import SlidingWindowDataset, deterministic_split_text, load_corpus_text
from app.core.storage import (
    get_experiment_dir,
    load_experiment_bundle,
    load_json,
    save_json,
    update_experiment_metadata,
)
from app.core.tokenizer import RegexTokenizer
from app.core.transformer import TransformerLanguageModel


def compute_accuracy_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> Dict[str, float]:
    """Compute Top-1, Top-3, and Top-5 next-token prediction accuracy from logits (N, V) and targets (N,)."""
    if logits.ndim != 2 or targets.ndim != 1:
        raise ValueError("Expected logits (N, V) and targets (N,).")
    n_tokens = targets.size(0)
    if n_tokens == 0:
        return {"top1_accuracy": 0.0, "top3_accuracy": 0.0, "top5_accuracy": 0.0}

    vocab_size = logits.size(-1)
    max_k = min(5, vocab_size)
    _, topk_indices = torch.topk(logits, k=max_k, dim=-1)  # (N, max_k)
    expanded_targets = targets.unsqueeze(1)  # (N, 1)

    top1 = (topk_indices[:, :1] == expanded_targets).any(dim=-1).float().mean().item()
    k3 = min(3, vocab_size)
    top3 = (topk_indices[:, :k3] == expanded_targets).any(dim=-1).float().mean().item()
    top5 = (topk_indices[:, :max_k] == expanded_targets).any(dim=-1).float().mean().item()

    return {
        "top1_accuracy": round(top1, 6),
        "top3_accuracy": round(top3, 6),
        "top5_accuracy": round(top5, 6),
    }


def evaluate_model_on_dataset(
    model: TransformerLanguageModel,
    dataset: SlidingWindowDataset,
    tokenizer: RegexTokenizer,
    batch_size: int = 32,
    max_examples: int = 20,
) -> Dict[str, object]:
    """Evaluate a TransformerLanguageModel on a SlidingWindowDataset."""
    if len(dataset) == 0:
        raise ValueError("Evaluation dataset contains zero sliding-window samples.")

    device = next(model.parameters()).device
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct_top1 = 0
    correct_top3 = 0
    correct_top5 = 0

    prediction_examples: List[dict] = []
    incorrect_predictions: List[dict] = []

    with torch.no_grad():
        for batch_inputs, batch_targets in loader:
            batch_inputs = batch_inputs.to(device)
            batch_targets = batch_targets.to(device)

            out = model(batch_inputs)
            logits = out["logits"]  # (B, T, V)
            bsz, seq_len, vocab_size = logits.shape

            flat_logits = logits.view(-1, vocab_size)
            flat_targets = batch_targets.view(-1)

            loss_sum = F.cross_entropy(flat_logits, flat_targets, reduction="sum").item()
            total_loss += loss_sum
            total_tokens += flat_targets.numel()

            max_k = min(5, vocab_size)
            probs = F.softmax(flat_logits, dim=-1)
            _, topk_idx = torch.topk(flat_logits, k=max_k, dim=-1)
            expanded_t = flat_targets.unsqueeze(1)

            correct_top1 += (topk_idx[:, :1] == expanded_t).any(dim=-1).sum().item()
            correct_top3 += (topk_idx[:, : min(3, vocab_size)] == expanded_t).any(dim=-1).sum().item()
            correct_top5 += (topk_idx[:, :max_k] == expanded_t).any(dim=-1).sum().item()

            # Collect concrete token-level examples from the final position of sequences
            if len(prediction_examples) < max_examples or len(incorrect_predictions) < max_examples:
                seq_probs = F.softmax(logits, dim=-1)
                for b in range(bsz):
                    pos = seq_len - 1
                    context_ids = batch_inputs[b].tolist()
                    expected_id = int(batch_targets[b, pos].item())
                    step_probs = seq_probs[b, pos]
                    predicted_id = int(torch.argmax(step_probs).item())
                    predicted_prob = float(step_probs[predicted_id].item())
                    expected_prob = float(step_probs[expected_id].item())

                    context_tokens = [tokenizer.id_to_token.get(i, "<unk>") for i in context_ids[-8:]]
                    example = {
                        "context_tokens": context_tokens,
                        "context_text": tokenizer.decode(context_ids[-8:], skip_special_tokens=False),
                        "expected_token": tokenizer.id_to_token.get(expected_id, "<unk>"),
                        "expected_id": expected_id,
                        "expected_probability": round(expected_prob, 6),
                        "predicted_token": tokenizer.id_to_token.get(predicted_id, "<unk>"),
                        "predicted_id": predicted_id,
                        "predicted_probability": round(predicted_prob, 6),
                        "is_correct": predicted_id == expected_id,
                    }
                    if len(prediction_examples) < max_examples:
                        prediction_examples.append(example)
                    if predicted_id != expected_id and len(incorrect_predictions) < max_examples:
                        incorrect_predictions.append(example)

    avg_loss = total_loss / max(1, total_tokens)
    perplexity = math.exp(min(avg_loss, 20.0))

    return {
        "cross_entropy_loss": round(avg_loss, 6),
        "perplexity": round(perplexity, 4),
        "top1_accuracy": round(correct_top1 / max(1, total_tokens), 6),
        "top3_accuracy": round(correct_top3 / max(1, total_tokens), 6),
        "top5_accuracy": round(correct_top5 / max(1, total_tokens), 6),
        "evaluated_tokens": total_tokens,
        "evaluated_samples": len(dataset),
        "prediction_examples": prediction_examples,
        "incorrect_predictions": incorrect_predictions,
    }


def evaluate_experiment(
    experiment_id: Optional[str] = None,
    force_recompute: bool = False,
    base_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Load an experiment checkpoint and evaluate it on its held-out test split."""
    resolved_id, model, tokenizer, config_blob, metadata = load_experiment_bundle(
        experiment_id=experiment_id,
        prefer_best=True,
        base_dir=base_dir,
    )
    exp_dir = get_experiment_dir(resolved_id, base_dir=base_dir)
    eval_path = exp_dir / "evaluation.json"

    if eval_path.exists() and not force_recompute:
        cached = load_json(eval_path)
        if isinstance(cached, dict):
            return cached

    training_cfg = config_blob.get("training_config", {})
    dataset_summary = config_blob.get("dataset_summary", {})
    corpus_id = str(metadata.get("corpus_id") or training_cfg.get("corpus_id", "shakespeare"))
    seq_len = int(dataset_summary.get("seq_len") or training_cfg.get("seq_len", 32))
    stride = int(training_cfg.get("stride", 1))
    seed = int(dataset_summary.get("seed", 42))

    # Reconstruct exact test split from persisted corpus or saved raw_test_text if custom
    raw_test_path = exp_dir / "test_split.txt"
    if raw_test_path.exists():
        test_text = raw_test_path.read_text(encoding="utf-8")
    else:
        raw_text = load_corpus_text(corpus_id)
        splits = deterministic_split_text(raw_text, seed=seed)
        test_text = splits.test_text

    test_ids = tokenizer.encode(test_text)
    effective_seq_len = min(seq_len, max(2, len(test_ids) - 1)) if len(test_ids) <= seq_len else seq_len
    test_dataset = SlidingWindowDataset(test_ids, seq_len=effective_seq_len, stride=stride)

    metrics = evaluate_model_on_dataset(
        model=model,
        dataset=test_dataset,
        tokenizer=tokenizer,
        batch_size=int(training_cfg.get("batch_size", 32)),
    )
    result = {
        "experiment_id": resolved_id,
        "corpus_id": corpus_id,
        "best_epoch": metadata.get("best_epoch"),
        **metrics,
    }
    save_json(eval_path, result)
    update_experiment_metadata(
        resolved_id,
        {
            "latest_perplexity": result["perplexity"],
            "latest_top1_accuracy": result["top1_accuracy"],
            "latest_top5_accuracy": result["top5_accuracy"],
        },
        base_dir=base_dir,
    )
    return result
