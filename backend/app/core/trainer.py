"""Asynchronous PyTorch training engine with AdamW, gradient clipping, early stopping, and WebSocket telemetry."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional, Set

import torch
from torch.utils.data import DataLoader

from app.config import ModelConfig, get_device
from app.core.dataset import prepare_datasets
from app.core.evaluator import evaluate_model_on_dataset
from app.core.storage import (
    generate_experiment_id,
    get_experiment_dir,
    initialize_experiment,
    load_json,
    save_checkpoint,
    save_json,
    update_experiment_metadata,
)
from app.core.transformer import TransformerLanguageModel


@dataclass
class TrainingConfig:
    corpus_id: str = "shakespeare"
    epochs: int = 15
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    seq_len: int = 32
    stride: int = 1
    grad_clip: float = 1.0
    early_stopping_patience: int = 4
    lowercase: bool = True
    seed: int = 42
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


class TrainingManager:
    """Thread-safe training orchestrator with live WebSocket telemetry broadcasting."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self._base_dir = base_dir
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._subscribers: Dict[str, Set[asyncio.Queue]] = {}
        self._state: Dict[str, object] = {
            "status": "idle",
            "experiment_id": None,
            "corpus_id": None,
            "current_epoch": 0,
            "total_epochs": 0,
            "batch_progress": 0.0,
            "train_loss": None,
            "val_loss": None,
            "perplexity": None,
            "top1_accuracy": None,
            "top5_accuracy": None,
            "learning_rate": None,
            "epoch_duration": None,
            "best_val_loss": None,
            "best_epoch": None,
            "early_stopped": False,
            "error": None,
        }
        self._active_history: List[dict] = []

    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def get_status(self) -> dict:
        with self._lock:
            return dict(self._state)

    def get_history(self, experiment_id: Optional[str] = None) -> List[dict]:
        target_id = experiment_id or self._state.get("experiment_id")
        if target_id:
            exp_dir = get_experiment_dir(str(target_id), base_dir=self._base_dir)
            hist = load_json(exp_dir / "history.json")
            if isinstance(hist, list):
                return hist
        with self._lock:
            return list(self._active_history)

    def subscribe(self, experiment_id: str, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=100)
        with self._lock:
            self._loop = loop
            self._subscribers.setdefault(experiment_id, set()).add(queue)
        return queue

    def unsubscribe(self, experiment_id: str, queue: asyncio.Queue) -> None:
        with self._lock:
            subs = self._subscribers.get(experiment_id)
            if subs and queue in subs:
                subs.remove(queue)
            if subs is not None and len(subs) == 0:
                self._subscribers.pop(experiment_id, None)

    def _emit_event(self, experiment_id: str, event: dict) -> None:
        with self._lock:
            loop = self._loop
            queues = list(self._subscribers.get(experiment_id, set()))
            queues.extend(list(self._subscribers.get("*", set())))
        if loop is None or not queues:
            return

        def _push() -> None:
            for q in queues:
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(event)
                except asyncio.QueueFull:
                    pass

        try:
            loop.call_soon_threadsafe(_push)
        except RuntimeError:
            pass

    def start_training(
        self,
        config: TrainingConfig,
        raw_text_override: Optional[str] = None,
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ) -> str:
        """Start background training and immediately return the new experiment_id."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("A training job is already running. Stop it before starting a new run.")
            if loop is not None:
                self._loop = loop

            self._stop_event.clear()
            experiment_id = generate_experiment_id()
            self._active_history = []
            self._state = {
                "status": "starting",
                "experiment_id": experiment_id,
                "corpus_id": config.corpus_id,
                "current_epoch": 0,
                "total_epochs": config.epochs,
                "batch_progress": 0.0,
                "train_loss": None,
                "val_loss": None,
                "perplexity": None,
                "top1_accuracy": None,
                "top5_accuracy": None,
                "learning_rate": config.learning_rate,
                "epoch_duration": None,
                "best_val_loss": None,
                "best_epoch": None,
                "early_stopped": False,
                "error": None,
            }

            self._thread = threading.Thread(
                target=self._run_training_job,
                args=(experiment_id, config, raw_text_override),
                daemon=True,
                name=f"trainer-{experiment_id}",
            )
            self._thread.start()
            return experiment_id

    def stop_training(self) -> dict:
        """Request graceful termination of the active training job."""
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                return {"stopped": False, "message": "No active training job is running.", "status": dict(self._state)}
            self._stop_event.set()
            self._state["status"] = "stopping"
            return {"stopped": True, "message": "Stop signal sent to training loop.", "status": dict(self._state)}

    def wait_for_completion(self, timeout: Optional[float] = None) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)

    def _run_training_job(
        self,
        experiment_id: str,
        config: TrainingConfig,
        raw_text_override: Optional[str] = None,
    ) -> None:
        try:
            torch.manual_seed(config.seed)
            device = get_device()

            bundle = prepare_datasets(
                corpus_id=config.corpus_id,
                seq_len=config.seq_len,
                stride=config.stride,
                lowercase=config.lowercase,
                seed=config.seed,
                raw_text_override=raw_text_override,
            )
            tokenizer = bundle["tokenizer"]
            train_ds = bundle["train_dataset"]
            val_ds = bundle["val_dataset"]
            test_ds = bundle["test_dataset"]
            effective_seq_len = int(bundle["seq_len"])

            if len(train_ds) == 0 or len(val_ds) == 0:
                raise ValueError("Dataset produced 0 training or validation sliding-window samples.")

            # Model configuration matches exact architectural spec: d_model=128, 4 heads, d_head=32, 2 blocks, d_ff=512, max_seq_len=32
            model_config = ModelConfig(
                vocab_size=tokenizer.vocab_size,
                d_model=128,
                n_heads=4,
                d_head=32,
                n_layers=2,
                d_ff=512,
                max_seq_len=32,
                dropout=config.dropout,
            )
            model = TransformerLanguageModel(model_config).to(device)
            param_count = model.count_parameters()["total_parameters"]

            dataset_summary = {
                "corpus_id": config.corpus_id,
                "seq_len": effective_seq_len,
                "stride": config.stride,
                "seed": config.seed,
                "lowercase": config.lowercase,
                "vocab_size": tokenizer.vocab_size,
                "train_samples": len(train_ds),
                "val_samples": len(val_ds),
                "test_samples": len(test_ds),
            }
            exp_dir = initialize_experiment(
                experiment_id=experiment_id,
                corpus_id=config.corpus_id,
                model_config=model_config,
                training_config=config.to_dict(),
                dataset_summary=dataset_summary,
                tokenizer=tokenizer,
                base_dir=self._base_dir,
            )
            (exp_dir / "test_split.txt").write_text(bundle["splits"].test_text, encoding="utf-8")
            update_experiment_metadata(
                experiment_id,
                {"total_parameters": param_count},
                base_dir=self._base_dir,
            )

            train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False)

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )

            best_val_loss = float("inf")
            best_epoch = 0
            epochs_without_improvement = 0
            history: List[dict] = []

            with self._lock:
                self._state["status"] = "running"

            self._emit_event(
                experiment_id,
                {
                    "type": "training_started",
                    "experiment_id": experiment_id,
                    "status": self.get_status(),
                },
            )

            for epoch in range(1, config.epochs + 1):
                if self._stop_event.is_set():
                    break

                epoch_start = time.perf_counter()
                model.train()
                running_loss = 0.0
                total_train_tokens = 0
                num_batches = max(1, len(train_loader))

                for batch_idx, (inp, tgt) in enumerate(train_loader, start=1):
                    if self._stop_event.is_set():
                        break

                    inp = inp.to(device)
                    tgt = tgt.to(device)

                    optimizer.zero_grad(set_to_none=True)
                    out = model(inp, targets=tgt)
                    loss = out["loss"]
                    loss.backward()

                    if config.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

                    optimizer.step()

                    batch_tokens = tgt.numel()
                    running_loss += loss.item() * batch_tokens
                    total_train_tokens += batch_tokens

                    progress = round(batch_idx / num_batches, 4)
                    with self._lock:
                        self._state["current_epoch"] = epoch
                        self._state["batch_progress"] = progress

                    if batch_idx == num_batches or batch_idx % max(1, num_batches // 4) == 0:
                        self._emit_event(
                            experiment_id,
                            {
                                "type": "batch_progress",
                                "experiment_id": experiment_id,
                                "epoch": epoch,
                                "total_epochs": config.epochs,
                                "batch_progress": progress,
                                "batch_loss": round(loss.item(), 6),
                            },
                        )

                if self._stop_event.is_set() and total_train_tokens == 0:
                    break

                train_loss = running_loss / max(1, total_train_tokens)
                val_metrics = self._evaluate_validation(model, val_loader, device)
                val_loss = val_metrics["val_loss"]
                perplexity = val_metrics["perplexity"]
                epoch_duration = round(time.perf_counter() - epoch_start, 4)
                current_lr = optimizer.param_groups[0]["lr"]

                improved = val_loss < best_val_loss
                if improved:
                    best_val_loss = val_loss
                    best_epoch = epoch
                    epochs_without_improvement = 0
                    save_checkpoint(
                        experiment_id=experiment_id,
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch,
                        train_loss=train_loss,
                        val_loss=val_loss,
                        filename="checkpoint_best.pt",
                        base_dir=self._base_dir,
                    )
                else:
                    epochs_without_improvement += 1

                save_checkpoint(
                    experiment_id=experiment_id,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    filename="checkpoint_last.pt",
                    base_dir=self._base_dir,
                )

                epoch_record = {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 6),
                    "val_loss": round(val_loss, 6),
                    "perplexity": round(perplexity, 4),
                    "top1_accuracy": val_metrics["top1_accuracy"],
                    "top5_accuracy": val_metrics["top5_accuracy"],
                    "learning_rate": current_lr,
                    "epoch_duration": epoch_duration,
                    "is_best": improved,
                }
                history.append(epoch_record)
                save_json(exp_dir / "history.json", history)

                with self._lock:
                    self._active_history = list(history)
                    self._state.update(
                        {
                            "current_epoch": epoch,
                            "batch_progress": 1.0,
                            "train_loss": epoch_record["train_loss"],
                            "val_loss": epoch_record["val_loss"],
                            "perplexity": epoch_record["perplexity"],
                            "top1_accuracy": epoch_record["top1_accuracy"],
                            "top5_accuracy": epoch_record["top5_accuracy"],
                            "learning_rate": current_lr,
                            "epoch_duration": epoch_duration,
                            "best_val_loss": round(best_val_loss, 6),
                            "best_epoch": best_epoch,
                        }
                    )

                update_experiment_metadata(
                    experiment_id,
                    {
                        "epochs_completed": epoch,
                        "best_epoch": best_epoch,
                        "best_val_loss": round(best_val_loss, 6),
                        "latest_train_loss": epoch_record["train_loss"],
                        "latest_val_loss": epoch_record["val_loss"],
                        "latest_perplexity": epoch_record["perplexity"],
                        "latest_top1_accuracy": epoch_record["top1_accuracy"],
                        "latest_top5_accuracy": epoch_record["top5_accuracy"],
                    },
                    base_dir=self._base_dir,
                )

                self._emit_event(
                    experiment_id,
                    {
                        "type": "epoch_completed",
                        "experiment_id": experiment_id,
                        "record": epoch_record,
                        "status": self.get_status(),
                    },
                )

                if self._stop_event.is_set():
                    break

                if (
                    config.early_stopping_patience > 0
                    and epochs_without_improvement >= config.early_stopping_patience
                ):
                    with self._lock:
                        self._state["early_stopped"] = True
                    break

            final_status = "stopped" if self._stop_event.is_set() else "completed"

            # Run held-out test evaluation on best checkpoint if available
            if (exp_dir / "checkpoint_best.pt").exists() and len(test_ds) > 0:
                best_ckpt = torch.load(exp_dir / "checkpoint_best.pt", map_location=device, weights_only=True)
                model.load_state_dict(best_ckpt["model_state_dict"])
                test_metrics = evaluate_model_on_dataset(
                    model=model,
                    dataset=test_ds,
                    tokenizer=tokenizer,
                    batch_size=config.batch_size,
                )
                test_payload = {
                    "experiment_id": experiment_id,
                    "corpus_id": config.corpus_id,
                    "best_epoch": best_epoch,
                    **test_metrics,
                }
                save_json(exp_dir / "evaluation.json", test_payload)
                update_experiment_metadata(
                    experiment_id,
                    {
                        "status": final_status,
                        "latest_perplexity": test_metrics["perplexity"],
                        "latest_top1_accuracy": test_metrics["top1_accuracy"],
                        "latest_top5_accuracy": test_metrics["top5_accuracy"],
                    },
                    base_dir=self._base_dir,
                )
            else:
                update_experiment_metadata(
                    experiment_id,
                    {"status": final_status},
                    base_dir=self._base_dir,
                )

            with self._lock:
                self._state["status"] = final_status

            self._emit_event(
                experiment_id,
                {
                    "type": "training_finished",
                    "experiment_id": experiment_id,
                    "status": self.get_status(),
                    "history": history,
                },
            )
        except Exception as exc:
            with self._lock:
                self._state["status"] = "failed"
                self._state["error"] = str(exc)
            if (get_experiment_dir(experiment_id, base_dir=self._base_dir) / "metadata.json").exists():
                update_experiment_metadata(
                    experiment_id,
                    {"status": "failed", "error": str(exc)},
                    base_dir=self._base_dir,
                )
            self._emit_event(
                experiment_id,
                {
                    "type": "training_failed",
                    "experiment_id": experiment_id,
                    "error": str(exc),
                    "status": self.get_status(),
                },
            )

    @staticmethod
    def _evaluate_validation(
        model: TransformerLanguageModel,
        val_loader: DataLoader,
        device: torch.device,
    ) -> dict:
        model.eval()
        total_loss = 0.0
        total_tokens = 0
        correct_top1 = 0
        correct_top5 = 0

        with torch.no_grad():
            for inp, tgt in val_loader:
                inp = inp.to(device)
                tgt = tgt.to(device)
                out = model(inp, targets=tgt)
                logits = out["logits"]
                vocab_size = logits.size(-1)
                flat_logits = logits.view(-1, vocab_size)
                flat_targets = tgt.view(-1)

                batch_tokens = flat_targets.numel()
                total_loss += out["loss"].item() * batch_tokens
                total_tokens += batch_tokens

                k5 = min(5, vocab_size)
                _, topk_idx = torch.topk(flat_logits, k=k5, dim=-1)
                expanded = flat_targets.unsqueeze(1)
                correct_top1 += (topk_idx[:, :1] == expanded).any(dim=-1).sum().item()
                correct_top5 += (topk_idx == expanded).any(dim=-1).sum().item()

        avg_loss = total_loss / max(1, total_tokens)
        perplexity = math.exp(min(avg_loss, 20.0))
        return {
            "val_loss": avg_loss,
            "perplexity": perplexity,
            "top1_accuracy": round(correct_top1 / max(1, total_tokens), 6),
            "top5_accuracy": round(correct_top5 / max(1, total_tokens), 6),
        }
