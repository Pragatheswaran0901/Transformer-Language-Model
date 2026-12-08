"""Experiment persistence linking checkpoints, vocabularies, configs, histories, and evaluations."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import uuid

import torch

from app.config import EXPERIMENTS_DIR, ModelConfig, ensure_directories, get_device
from app.core.tokenizer import RegexTokenizer
from app.core.transformer import TransformerLanguageModel


def generate_experiment_id(prefix: str = "exp") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    short = uuid.uuid4().hex[:6]
    return f"{prefix}_{stamp}_{short}"


def get_experiment_dir(experiment_id: str, base_dir: Optional[Path] = None) -> Path:
    root = base_dir if base_dir is not None else EXPERIMENTS_DIR
    return root / experiment_id


def save_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_json(path: Path) -> Optional[dict | list]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def initialize_experiment(
    experiment_id: str,
    corpus_id: str,
    model_config: ModelConfig,
    training_config: dict,
    dataset_summary: dict,
    tokenizer: RegexTokenizer,
    base_dir: Optional[Path] = None,
) -> Path:
    """Create a fresh experiment directory with vocabulary, config, and initial metadata."""
    ensure_directories()
    exp_dir = get_experiment_dir(experiment_id, base_dir=base_dir)
    if exp_dir.exists():
        raise FileExistsError(f"Experiment '{experiment_id}' already exists.")
    exp_dir.mkdir(parents=True, exist_ok=False)

    tokenizer.save_vocabulary(exp_dir / "vocabulary.json")
    save_json(
        exp_dir / "config.json",
        {
            "model_config": model_config.to_dict(),
            "training_config": training_config,
            "dataset_summary": dataset_summary,
        },
    )
    save_json(exp_dir / "history.json", [])

    now = datetime.now(timezone.utc).isoformat()
    metadata = {
        "experiment_id": experiment_id,
        "corpus_id": corpus_id,
        "status": "running",
        "created_at": now,
        "updated_at": now,
        "epochs_completed": 0,
        "target_epochs": training_config.get("epochs", 10),
        "best_epoch": None,
        "best_val_loss": None,
        "latest_train_loss": None,
        "latest_val_loss": None,
        "latest_perplexity": None,
        "latest_top1_accuracy": None,
        "latest_top5_accuracy": None,
        "vocab_size": tokenizer.vocab_size,
        "total_parameters": None,
        "train_samples": dataset_summary.get("train_samples", 0),
        "val_samples": dataset_summary.get("val_samples", 0),
        "test_samples": dataset_summary.get("test_samples", 0),
        "device": str(get_device()),
    }
    save_json(exp_dir / "metadata.json", metadata)
    return exp_dir


def update_experiment_metadata(
    experiment_id: str,
    updates: Dict[str, object],
    base_dir: Optional[Path] = None,
) -> dict:
    exp_dir = get_experiment_dir(experiment_id, base_dir=base_dir)
    meta_path = exp_dir / "metadata.json"
    metadata = load_json(meta_path) or {}
    if not isinstance(metadata, dict):
        metadata = {}
    metadata.update(updates)
    metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
    save_json(meta_path, metadata)
    return metadata


def save_checkpoint(
    experiment_id: str,
    model: TransformerLanguageModel,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_loss: float,
    val_loss: float,
    filename: str = "checkpoint_best.pt",
    base_dir: Optional[Path] = None,
) -> Path:
    exp_dir = get_experiment_dir(experiment_id, base_dir=base_dir)
    ckpt_path = exp_dir / filename
    torch.save(
        {
            "experiment_id": experiment_id,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "model_config": model.config.to_dict(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        ckpt_path,
    )
    return ckpt_path


def list_experiments(base_dir: Optional[Path] = None) -> List[dict]:
    """Return metadata for all persisted experiments sorted newest-first."""
    ensure_directories()
    root = base_dir if base_dir is not None else EXPERIMENTS_DIR
    if not root.exists():
        return []
    items: List[dict] = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        meta = load_json(child / "metadata.json")
        if isinstance(meta, dict):
            meta["has_best_checkpoint"] = (child / "checkpoint_best.pt").exists()
            meta["has_evaluation"] = (child / "evaluation.json").exists()
            items.append(meta)
    items.sort(key=lambda m: str(m.get("created_at", "")), reverse=True)
    return items


def resolve_experiment_id(
    experiment_id: Optional[str] = None,
    base_dir: Optional[Path] = None,
) -> Optional[str]:
    """Return the given experiment_id or fall back to the most recent experiment with a checkpoint."""
    if experiment_id:
        exp_dir = get_experiment_dir(experiment_id, base_dir=base_dir)
        if not exp_dir.exists():
            raise FileNotFoundError(f"Experiment '{experiment_id}' not found.")
        return experiment_id

    experiments = list_experiments(base_dir=base_dir)
    for exp in experiments:
        if exp.get("has_best_checkpoint"):
            return str(exp["experiment_id"])
    return str(experiments[0]["experiment_id"]) if experiments else None


def load_experiment_bundle(
    experiment_id: Optional[str] = None,
    prefer_best: bool = True,
    base_dir: Optional[Path] = None,
) -> Tuple[str, TransformerLanguageModel, RegexTokenizer, dict, dict]:
    """Load model, tokenizer, config, and metadata for a persisted experiment."""
    resolved_id = resolve_experiment_id(experiment_id, base_dir=base_dir)
    if not resolved_id:
        raise FileNotFoundError("No trained experiments exist yet.")

    exp_dir = get_experiment_dir(resolved_id, base_dir=base_dir)
    vocab_path = exp_dir / "vocabulary.json"
    config_path = exp_dir / "config.json"
    meta_path = exp_dir / "metadata.json"

    if not vocab_path.exists() or not config_path.exists():
        raise FileNotFoundError(f"Experiment '{resolved_id}' is missing vocabulary or config.")

    tokenizer = RegexTokenizer.load_vocabulary(vocab_path)
    config_blob = load_json(config_path)
    metadata = load_json(meta_path) or {}

    model_cfg_dict = config_blob["model_config"]
    model_cfg = ModelConfig(**model_cfg_dict)
    device = get_device()
    model = TransformerLanguageModel(model_cfg).to(device)

    ckpt_candidates = (
        [exp_dir / "checkpoint_best.pt", exp_dir / "checkpoint_last.pt"]
        if prefer_best
        else [exp_dir / "checkpoint_last.pt", exp_dir / "checkpoint_best.pt"]
    )
    ckpt_file = next((c for c in ckpt_candidates if c.exists()), None)
    if ckpt_file is None:
        raise FileNotFoundError(f"No checkpoint found for experiment '{resolved_id}'.")

    checkpoint = torch.load(ckpt_file, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return resolved_id, model, tokenizer, config_blob, metadata
