"""Dataset management, deterministic splitting, and sliding-window sequence generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import re
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from app.config import CORPORA_DIR, UPLOADS_DIR, ensure_directories
from app.core.tokenizer import RegexTokenizer


BUILTIN_CORPORA: Dict[str, dict] = {
    "shakespeare": {
        "id": "shakespeare",
        "name": "Shakespeare Plays & Verse",
        "description": "Dramatic scenes and dialogue inspired by classical English verse.",
        "filename": "shakespeare.txt",
    },
    "tinystories": {
        "id": "tinystories",
        "name": "TinyStories Narrative Corpus",
        "description": "Simple, coherent short stories with clear narrative cause and effect.",
        "filename": "tinystories.txt",
    },
    "ai_science": {
        "id": "ai_science",
        "name": "AI & Transformer Science",
        "description": "Technical prose covering self-attention, optimization, and language models.",
        "filename": "ai_science.txt",
    },
}


@dataclass
class SplitData:
    train_text: str
    val_text: str
    test_text: str


class SlidingWindowDataset(Dataset):
    """PyTorch Dataset yielding (input_ids, target_ids) shifted by exactly 1 token."""

    def __init__(self, token_ids: Sequence[int], seq_len: int, stride: int = 1) -> None:
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2.")
        if stride < 1:
            raise ValueError("stride must be at least 1.")

        self.seq_len = seq_len
        self.stride = stride
        self.tokens = list(token_ids)
        self.samples: List[Tuple[List[int], List[int]]] = []

        # Each sample needs seq_len input tokens + 1 shifted target token => seq_len + 1 tokens
        max_start = len(self.tokens) - (seq_len + 1)
        if max_start >= 0:
            for start in range(0, max_start + 1, stride):
                inp = self.tokens[start : start + seq_len]
                tgt = self.tokens[start + 1 : start + seq_len + 1]
                self.samples.append((inp, tgt))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        inp, tgt = self.samples[idx]
        return (
            torch.tensor(inp, dtype=torch.long),
            torch.tensor(tgt, dtype=torch.long),
        )


def list_available_corpora() -> List[dict]:
    """List built-in corpora, combined corpus, and any custom uploaded corpora."""
    ensure_directories()
    items: List[dict] = []

    total_chars = 0
    for cid, meta in BUILTIN_CORPORA.items():
        path = CORPORA_DIR / meta["filename"]
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        total_chars += len(text)
        items.append(
            {
                "id": cid,
                "name": meta["name"],
                "description": meta["description"],
                "source": "builtin",
                "char_count": len(text),
                "word_count": len(re.findall(r"\S+", text)),
                "line_count": len([ln for ln in text.splitlines() if ln.strip()]),
            }
        )

    combined_text = load_corpus_text("combined")
    items.append(
        {
            "id": "combined",
            "name": "Combined Multi-Domain Corpus",
            "description": "Shakespeare + TinyStories + AI/Science unified training corpus.",
            "source": "builtin",
            "char_count": len(combined_text),
            "word_count": len(re.findall(r"\S+", combined_text)),
            "line_count": len([ln for ln in combined_text.splitlines() if ln.strip()]),
        }
    )

    for upload_file in sorted(UPLOADS_DIR.glob("*.txt")):
        cid = f"custom:{upload_file.stem}"
        text = upload_file.read_text(encoding="utf-8")
        items.append(
            {
                "id": cid,
                "name": f"Custom: {upload_file.stem}",
                "description": f"User-uploaded corpus ({upload_file.name}).",
                "source": "custom",
                "char_count": len(text),
                "word_count": len(re.findall(r"\S+", text)),
                "line_count": len([ln for ln in text.splitlines() if ln.strip()]),
            }
        )

    return items


def save_custom_corpus(name: str, content: str) -> str:
    """Persist a custom text corpus safely and return its corpus ID."""
    ensure_directories()
    cleaned_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_") or "custom_corpus"
    if not content.strip():
        raise ValueError("Uploaded corpus content cannot be empty.")
    target = UPLOADS_DIR / f"{cleaned_name}.txt"
    target.write_text(content.strip() + "\n", encoding="utf-8")
    return f"custom:{cleaned_name}"


def load_corpus_text(corpus_id: str) -> str:
    """Load raw text for a built-in, combined, or custom corpus."""
    ensure_directories()
    if corpus_id in BUILTIN_CORPORA:
        path = CORPORA_DIR / BUILTIN_CORPORA[corpus_id]["filename"]
        if not path.exists():
            raise FileNotFoundError(f"Built-in corpus '{corpus_id}' not found at {path}.")
        return path.read_text(encoding="utf-8")

    if corpus_id == "combined":
        parts = []
        for cid in BUILTIN_CORPORA:
            path = CORPORA_DIR / BUILTIN_CORPORA[cid]["filename"]
            if path.exists():
                parts.append(path.read_text(encoding="utf-8").strip())
        return "\n\n".join(parts) + "\n"

    if corpus_id.startswith("custom:"):
        stem = corpus_id.split(":", 1)[1]
        safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_")
        path = UPLOADS_DIR / f"{safe_stem}.txt"
        if not path.exists():
            raise FileNotFoundError(f"Custom corpus '{corpus_id}' not found.")
        return path.read_text(encoding="utf-8")

    raise ValueError(f"Unknown corpus_id: '{corpus_id}'.")


def deterministic_split_text(
    text: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> SplitData:
    """Deterministically split text into non-overlapping train, val, and test segments.

    Splitting happens at the unit (non-empty line/sentence) level before tokenization
    and sliding-window creation to guarantee zero data leakage across splits.
    """
    if not (0.0 < train_ratio < 1.0) or not (0.0 < val_ratio < 1.0):
        raise ValueError("train_ratio and val_ratio must be in (0, 1).")
    if train_ratio + val_ratio >= 0.99:
        raise ValueError("train_ratio + val_ratio must leave room for test split.")

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 3:
        # Fallback for very small synthetic texts: split by sentence or whitespace chunks
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
        if len(sentences) >= 3:
            lines = sentences
        else:
            words = text.strip().split()
            if len(words) < 6:
                raise ValueError("Corpus is too small to split into train, validation, and test sets.")
            chunk_size = max(2, len(words) // 5)
            lines = [" ".join(words[i : i + chunk_size]) for i in range(0, len(words), chunk_size)]

    indices = list(range(len(lines)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    n_total = len(indices)
    n_train = max(1, int(round(n_total * train_ratio)))
    n_val = max(1, int(round(n_total * val_ratio)))
    if n_train + n_val >= n_total:
        n_train = max(1, n_total - 2)
        n_val = 1

    train_idx = sorted(indices[:n_train])
    val_idx = sorted(indices[n_train : n_train + n_val])
    test_idx = sorted(indices[n_train + n_val :])

    return SplitData(
        train_text="\n".join(lines[i] for i in train_idx),
        val_text="\n".join(lines[i] for i in val_idx),
        test_text="\n".join(lines[i] for i in test_idx),
    )


def prepare_datasets(
    corpus_id: str,
    seq_len: int = 32,
    stride: int = 1,
    lowercase: bool = True,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    raw_text_override: Optional[str] = None,
) -> dict:
    """Prepare tokenizer (fit ONLY on train split) and sliding-window datasets for train/val/test."""
    raw_text = raw_text_override if raw_text_override is not None else load_corpus_text(corpus_id)
    splits = deterministic_split_text(raw_text, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed)

    tokenizer = RegexTokenizer(lowercase=lowercase)
    # Strict anti-leakage rule: vocabulary is built exclusively from training text
    tokenizer.build_vocabulary(splits.train_text)

    train_ids = tokenizer.encode(splits.train_text)
    val_ids = tokenizer.encode(splits.val_text)
    test_ids = tokenizer.encode(splits.test_text)

    # Adapt effective seq_len if a tiny synthetic corpus is shorter than requested seq_len
    min_split_len = min(len(train_ids), len(val_ids), len(test_ids))
    effective_seq_len = min(seq_len, max(2, min_split_len - 1)) if min_split_len <= seq_len else seq_len

    train_ds = SlidingWindowDataset(train_ids, seq_len=effective_seq_len, stride=stride)
    val_ds = SlidingWindowDataset(val_ids, seq_len=effective_seq_len, stride=stride)
    test_ds = SlidingWindowDataset(test_ids, seq_len=effective_seq_len, stride=stride)

    return {
        "corpus_id": corpus_id,
        "raw_text": raw_text,
        "splits": splits,
        "tokenizer": tokenizer,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "train_dataset": train_ds,
        "val_dataset": val_ds,
        "test_dataset": test_ds,
        "seq_len": effective_seq_len,
        "requested_seq_len": seq_len,
        "stride": stride,
        "seed": seed,
    }


def build_dataset_statistics(
    corpus_id: str,
    seq_len: int = 32,
    stride: int = 1,
    lowercase: bool = True,
    preview_limit: int = 6,
) -> dict:
    """Compute full dataset, split, vocabulary, and sliding-window preview statistics."""
    bundle = prepare_datasets(
        corpus_id=corpus_id,
        seq_len=seq_len,
        stride=stride,
        lowercase=lowercase,
    )
    raw_text: str = bundle["raw_text"]
    tokenizer: RegexTokenizer = bundle["tokenizer"]
    splits: SplitData = bundle["splits"]
    train_ids: List[int] = bundle["train_ids"]
    val_ids: List[int] = bundle["val_ids"]
    test_ids: List[int] = bundle["test_ids"]
    train_ds: SlidingWindowDataset = bundle["train_dataset"]
    val_ds: SlidingWindowDataset = bundle["val_dataset"]
    test_ds: SlidingWindowDataset = bundle["test_dataset"]

    window_previews = []
    for idx in range(min(preview_limit, len(train_ds))):
        inp_ids, tgt_ids = train_ds.samples[idx]
        window_previews.append(
            {
                "index": idx,
                "input_ids": inp_ids,
                "target_ids": tgt_ids,
                "input_tokens": [tokenizer.id_to_token.get(i, "<unk>") for i in inp_ids],
                "target_tokens": [tokenizer.id_to_token.get(i, "<unk>") for i in tgt_ids],
            }
        )

    val_unk = sum(1 for tid in val_ids if tid == tokenizer.unk_id)
    test_unk = sum(1 for tid in test_ids if tid == tokenizer.unk_id)

    return {
        "corpus_id": corpus_id,
        "char_count": len(raw_text),
        "word_count": len(re.findall(r"\S+", raw_text)),
        "token_count": len(train_ids) + len(val_ids) + len(test_ids),
        "vocab_size": tokenizer.vocab_size,
        "lowercase": lowercase,
        "seq_len": bundle["seq_len"],
        "stride": stride,
        "preview_text": raw_text[:1500],
        "splits": {
            "train": {
                "chars": len(splits.train_text),
                "tokens": len(train_ids),
                "samples": len(train_ds),
                "unknown_tokens": 0,
            },
            "validation": {
                "chars": len(splits.val_text),
                "tokens": len(val_ids),
                "samples": len(val_ds),
                "unknown_tokens": val_unk,
            },
            "test": {
                "chars": len(splits.test_text),
                "tokens": len(test_ids),
                "samples": len(test_ds),
                "unknown_tokens": test_unk,
            },
        },
        "tokenizer_stats": tokenizer.get_statistics(),
        "sliding_window_previews": window_previews,
    }
