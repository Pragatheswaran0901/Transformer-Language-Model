"""Automated tests for held-out test set evaluation metrics."""

import math
from pathlib import Path
import torch

from app.config import ModelConfig
from app.core.dataset import SlidingWindowDataset
from app.core.evaluator import compute_accuracy_metrics, evaluate_experiment, evaluate_model_on_dataset
from app.core.tokenizer import RegexTokenizer
from app.core.trainer import TrainingConfig, TrainingManager
from app.core.transformer import TransformerLanguageModel


def test_compute_accuracy_metrics_exact():
    # 2 examples, vocab_size=6
    logits = torch.tensor(
        [
            [0.1, 5.0, 2.0, 1.0, 0.2, 0.0],  # top-1 is 1
            [0.1, 1.0, 4.0, 3.0, 2.0, 0.0],  # top-1 is 2, top-3 includes 2, 3, 4
        ]
    )
    targets = torch.tensor([1, 4])
    metrics = compute_accuracy_metrics(logits, targets)
    assert metrics["top1_accuracy"] == 0.5
    assert metrics["top3_accuracy"] == 1.0
    assert metrics["top5_accuracy"] == 1.0


def test_evaluate_model_and_experiment(tmp_path: Path):
    tok = RegexTokenizer()
    tok.build_vocabulary("alpha beta gamma delta epsilon zeta eta theta")
    ds = SlidingWindowDataset(tok.encode("alpha beta gamma delta epsilon zeta eta theta"), seq_len=4)
    model = TransformerLanguageModel(ModelConfig(vocab_size=tok.vocab_size))

    res = evaluate_model_on_dataset(model, ds, tok, batch_size=2)
    assert res["evaluated_tokens"] > 0
    assert math.isclose(res["perplexity"], math.exp(res["cross_entropy_loss"]), rel_tol=1e-2)
    assert 0.0 <= res["top1_accuracy"] <= res["top3_accuracy"] <= res["top5_accuracy"] <= 1.0

    # End-to-end experiment evaluation via TrainingManager
    corpus = "\n".join(
        [
            "alpha beta gamma delta epsilon.",
            "gamma delta alpha beta epsilon.",
            "beta gamma delta alpha epsilon.",
            "delta epsilon alpha beta gamma.",
        ]
        * 5
    )
    manager = TrainingManager(base_dir=tmp_path)
    exp_id = manager.start_training(
        TrainingConfig(corpus_id="synthetic_eval", epochs=2, batch_size=4, seq_len=6),
        raw_text_override=corpus,
    )
    manager.wait_for_completion(timeout=30.0)

    eval_out = evaluate_experiment(experiment_id=exp_id, force_recompute=True, base_dir=tmp_path)
    assert eval_out["experiment_id"] == exp_id
    assert eval_out["perplexity"] >= 1.0
    assert len(eval_out["prediction_examples"]) > 0
