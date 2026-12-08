"""Custom regex-based tokenizer with vocabulary building, persistence, and inspection."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple


SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>")
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[^\w\s]")
PUNCTUATION_NO_LEADING_SPACE = set(".,!?;:%)]}")
PUNCTUATION_NO_TRAILING_SPACE = set("([{$")


@dataclass
class TokenInspectionItem:
    position: int
    token: str
    token_id: int
    is_special: bool
    is_unknown: bool
    frequency: int
    start: int
    end: int


class RegexTokenizer:
    """Deterministic regex tokenizer supporting lowercase normalization and vocabulary persistence."""

    def __init__(self, lowercase: bool = True) -> None:
        self.lowercase = lowercase
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.token_frequencies: Dict[str, int] = {}
        self.total_corpus_tokens: int = 0
        self._init_special_tokens()

    def _init_special_tokens(self) -> None:
        self.token_to_id = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        self.id_to_token = {idx: tok for idx, tok in enumerate(SPECIAL_TOKENS)}

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[EOS_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def normalize(self, text: str) -> str:
        return text.lower() if self.lowercase else text

    def tokenize(self, text: str) -> List[str]:
        normalized = self.normalize(text)
        return TOKEN_PATTERN.findall(normalized)

    def tokenize_with_spans(self, text: str) -> List[Tuple[str, int, int]]:
        normalized = self.normalize(text)
        return [(m.group(0), m.start(), m.end()) for m in TOKEN_PATTERN.finditer(normalized)]

    def build_vocabulary(
        self,
        corpus: str,
        min_freq: int = 1,
        max_vocab_size: Optional[int] = None,
    ) -> Dict[str, int]:
        """Build vocabulary strictly from the provided training corpus."""
        self._init_special_tokens()
        tokens = self.tokenize(corpus)
        self.total_corpus_tokens = len(tokens)
        counts = Counter(tokens)
        self.token_frequencies = dict(counts)

        # Sort deterministically by descending frequency, then lexicographically
        sorted_tokens = sorted(
            ((tok, freq) for tok, freq in counts.items() if freq >= min_freq and tok not in self.token_to_id),
            key=lambda item: (-item[1], item[0]),
        )

        if max_vocab_size is not None:
            capacity = max(0, max_vocab_size - len(SPECIAL_TOKENS))
            sorted_tokens = sorted_tokens[:capacity]

        for tok, _ in sorted_tokens:
            idx = len(self.token_to_id)
            self.token_to_id[tok] = idx
            self.id_to_token[idx] = tok

        return dict(self.token_to_id)

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        tokens = self.tokenize(text)
        ids = [self.token_to_id.get(tok, self.unk_id) for tok in tokens]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        tokens: List[str] = []
        for idx in token_ids:
            tok = self.id_to_token.get(int(idx), UNK_TOKEN)
            if skip_special_tokens and tok in SPECIAL_TOKENS:
                continue
            tokens.append(tok)

        if not tokens:
            return ""

        pieces: List[str] = []
        for tok in tokens:
            if not pieces:
                pieces.append(tok)
            elif tok in PUNCTUATION_NO_LEADING_SPACE:
                pieces.append(tok)
            elif pieces[-1] in PUNCTUATION_NO_TRAILING_SPACE:
                pieces.append(tok)
            else:
                pieces.append(" " + tok)
        return "".join(pieces)

    def inspect(self, text: str) -> Dict[str, object]:
        """Return detailed tokenization, IDs, unknown counts, and character spans."""
        spans = self.tokenize_with_spans(text)
        items: List[dict] = []
        unk_count = 0
        for pos, (tok, start, end) in enumerate(spans):
            token_id = self.token_to_id.get(tok, self.unk_id)
            is_unknown = tok not in self.token_to_id
            if is_unknown:
                unk_count += 1
            items.append(
                {
                    "position": pos,
                    "token": tok,
                    "token_id": token_id,
                    "is_special": tok in SPECIAL_TOKENS,
                    "is_unknown": is_unknown,
                    "frequency": self.token_frequencies.get(tok, 0),
                    "start": start,
                    "end": end,
                }
            )
        return {
            "original_text": text,
            "normalized_text": self.normalize(text),
            "lowercase": self.lowercase,
            "token_count": len(items),
            "unknown_count": unk_count,
            "tokens": [it["token"] for it in items],
            "token_ids": [it["token_id"] for it in items],
            "items": items,
        }

    def get_statistics(self, sample_text: Optional[str] = None) -> Dict[str, object]:
        """Compute vocabulary and frequency statistics."""
        top_tokens = [
            {
                "token": tok,
                "id": self.token_to_id.get(tok, self.unk_id),
                "frequency": freq,
                "in_vocab": tok in self.token_to_id,
            }
            for tok, freq in sorted(
                self.token_frequencies.items(),
                key=lambda item: (-item[1], item[0]),
            )[:50]
        ]

        unknown_count = 0
        evaluated_tokens = 0
        if sample_text is not None:
            toks = self.tokenize(sample_text)
            evaluated_tokens = len(toks)
            unknown_count = sum(1 for tok in toks if tok not in self.token_to_id)

        return {
            "vocab_size": self.vocab_size,
            "special_tokens": list(SPECIAL_TOKENS),
            "unique_corpus_tokens": len(self.token_frequencies),
            "total_corpus_tokens": self.total_corpus_tokens,
            "lowercase": self.lowercase,
            "unknown_token_count": unknown_count,
            "evaluated_token_count": evaluated_tokens,
            "top_tokens": top_tokens,
        }

    def to_dict(self) -> Dict[str, object]:
        return {
            "lowercase": self.lowercase,
            "token_to_id": self.token_to_id,
            "token_frequencies": self.token_frequencies,
            "total_corpus_tokens": self.total_corpus_tokens,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "RegexTokenizer":
        tokenizer = cls(lowercase=bool(data.get("lowercase", True)))
        raw_map = data.get("token_to_id", {})
        if not isinstance(raw_map, dict) or not raw_map:
            raise ValueError("Invalid vocabulary data: missing token_to_id mapping.")
        tokenizer.token_to_id = {str(k): int(v) for k, v in raw_map.items()}
        tokenizer.id_to_token = {int(v): str(k) for k, v in tokenizer.token_to_id.items()}
        raw_freqs = data.get("token_frequencies", {})
        tokenizer.token_frequencies = {str(k): int(v) for k, v in raw_freqs.items()} if isinstance(raw_freqs, dict) else {}
        tokenizer.total_corpus_tokens = int(data.get("total_corpus_tokens", 0))
        return tokenizer

    def save_vocabulary(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load_vocabulary(cls, path: str | Path) -> "RegexTokenizer":
        target = Path(path)
        data = json.loads(target.read_text(encoding="utf-8"))
        return cls.from_dict(data)
