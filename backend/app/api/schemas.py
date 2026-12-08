"""Pydantic schemas for request validation and structured API responses."""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class CorpusUploadRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    content: str = Field(..., min_length=10)


class TokenizerEncodeRequest(BaseModel):
    text: str = Field(..., min_length=0)
    corpus_id: str = Field(default="shakespeare")
    experiment_id: Optional[str] = None
    lowercase: bool = True
    add_bos: bool = False
    add_eos: bool = False


class TokenizerDecodeRequest(BaseModel):
    token_ids: List[int] = Field(..., min_length=0)
    corpus_id: str = Field(default="shakespeare")
    experiment_id: Optional[str] = None
    lowercase: bool = True
    skip_special_tokens: bool = True


class TrainStartRequest(BaseModel):
    corpus_id: str = Field(default="shakespeare")
    epochs: int = Field(default=15, ge=1, le=200)
    batch_size: int = Field(default=32, ge=1, le=256)
    learning_rate: float = Field(default=1e-3, gt=0.0, le=0.1)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    seq_len: int = Field(default=32, ge=2, le=32)
    stride: int = Field(default=1, ge=1, le=32)
    grad_clip: float = Field(default=1.0, ge=0.0, le=10.0)
    early_stopping_patience: int = Field(default=4, ge=0, le=50)
    lowercase: bool = True
    seed: int = Field(default=42, ge=0)
    dropout: float = Field(default=0.1, ge=0.0, le=0.5)


class NextTokenPredictRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    experiment_id: Optional[str] = None
    strategy: Literal["greedy", "sampling"] = "greedy"
    temperature: float = Field(default=1.0, ge=0.1, le=2.0)
    top_k: int = Field(default=10, ge=1, le=100)


class GenerateTextRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    experiment_id: Optional[str] = None
    max_new_tokens: int = Field(default=24, ge=1, le=128)
    strategy: Literal["greedy", "sampling"] = "sampling"
    temperature: float = Field(default=0.8, ge=0.1, le=2.0)
    top_k: int = Field(default=10, ge=1, le=100)


class AttentionVisualizeRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    experiment_id: Optional[str] = None
