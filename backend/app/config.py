"""Configuration and architectural constants for Transformer Intelligence Studio."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import torch


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "app" / "data"
CORPORA_DIR = DATA_DIR / "corpora"
STORAGE_DIR = BASE_DIR / "storage"
EXPERIMENTS_DIR = STORAGE_DIR / "experiments"
UPLOADS_DIR = STORAGE_DIR / "uploads"


def ensure_directories() -> None:
    """Create required data and storage directories if they do not exist."""
    for directory in (DATA_DIR, CORPORA_DIR, STORAGE_DIR, EXPERIMENTS_DIR, UPLOADS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def get_device() -> torch.device:
    """Select CUDA if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class ModelConfig:
    """Exact decoder-only Transformer architecture specification."""

    vocab_size: int = 512
    d_model: int = 128
    n_heads: int = 4
    d_head: int = 32
    n_layers: int = 2
    d_ff: int = 512
    max_seq_len: int = 32
    dropout: float = 0.1
    norm_first: bool = True
    activation: str = "GELU"
    positional_encoding: str = "Sinusoidal"

    def validate(self) -> None:
        if self.d_model != self.n_heads * self.d_head:
            raise ValueError(
                f"d_model ({self.d_model}) must equal n_heads * d_head ({self.n_heads} * {self.d_head})."
            )
        if self.vocab_size < 4:
            raise ValueError("vocab_size must be at least 4 to hold special tokens.")
        if self.max_seq_len < 2:
            raise ValueError("max_seq_len must be at least 2.")

    def to_dict(self) -> dict:
        return asdict(self)
