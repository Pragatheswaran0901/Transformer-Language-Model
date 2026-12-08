"""Automated tests for training loop, gradient updates, early stopping, and checkpoint persistence."""

from pathlib import Path
import torch

from app.config import ModelConfig
from app.core.storage import load_experiment_bundle
from app.core.trainer import TrainingConfig, TrainingManager
from app.core.transformer import TransformerLanguageModel


SYNTHETIC_CORPUS = "\n".join(
    [
        "the small silver cat sleeps beside the warm fire every night.",
        "a little brown bird sings sweet songs in the tall oak tree.",
        "the stars shine brightly above the quiet green valley.",
        "water flows gently over smooth stones in the clear brook.",
        "children read ancient stories beneath the silver moon.",
        "patience and wisdom guide every traveler along the mountain path.",
        "the baker carried warm sweet buns along the garden road.",
        "gentle winds blow softly across the meadow at dawn.",
        "the frog watched the white paper boat glide past green leaves.",
        "bright golden petals open slowly toward the morning sun.",
    ]
    * 4
)


def test_gradient_updates_and_loss_decrease():
    torch.manual_seed(7)
    cfg = ModelConfig(vocab_size=30, dropout=0.0)
    model = TransformerLanguageModel(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    x = torch.randint(4, 25, (4, 8))
    y = torch.roll(x, shifts=-1, dims=1)

    initial_weight = model.lm_head.weight.detach().clone()
    initial_loss = model(x, targets=y)["loss"].item()

    for _ in range(8):
        optimizer.zero_grad()
        loss = model(x, targets=y)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    final_loss = model(x, targets=y)["loss"].item()
    assert not torch.allclose(initial_weight, model.lm_head.weight)
    assert final_loss < initial_loss


def test_training_manager_lifecycle_and_persistence(tmp_path: Path):
    manager = TrainingManager(base_dir=tmp_path)
    cfg = TrainingConfig(
        corpus_id="synthetic_test",
        epochs=4,
        batch_size=8,
        learning_rate=2e-3,
        seq_len=8,
        stride=1,
        early_stopping_patience=2,
        dropout=0.0,
    )
    exp_id = manager.start_training(cfg, raw_text_override=SYNTHETIC_CORPUS)
    manager.wait_for_completion(timeout=30.0)

    status = manager.get_status()
    assert status["status"] == "completed"
    assert status["experiment_id"] == exp_id
    assert status["current_epoch"] >= 1

    exp_dir = tmp_path / exp_id
    assert (exp_dir / "vocabulary.json").exists()
    assert (exp_dir / "config.json").exists()
    assert (exp_dir / "checkpoint_best.pt").exists()
    assert (exp_dir / "history.json").exists()
    assert (exp_dir / "evaluation.json").exists()

    resolved_id, loaded_model, loaded_tok, _, _ = load_experiment_bundle(
        experiment_id=exp_id,
        base_dir=tmp_path,
    )
    assert resolved_id == exp_id
    assert loaded_model.config.vocab_size == loaded_tok.vocab_size
