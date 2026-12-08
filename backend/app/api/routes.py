"""REST API and WebSocket routes for Transformer Intelligence Studio."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
import torch

from app.config import ModelConfig, get_device
from app.core.dataset import (
    build_dataset_statistics,
    list_available_corpora,
    prepare_datasets,
    save_custom_corpus,
)
from app.core.evaluator import evaluate_experiment
from app.core.inference import (
    generate_text_for_experiment,
    predict_next_token_for_experiment,
    visualize_attention_for_experiment,
)
from app.core.storage import (
    get_experiment_dir,
    list_experiments,
    load_experiment_bundle,
    load_json,
)
from app.core.tokenizer import RegexTokenizer
from app.core.trainer import TrainingConfig, TrainingManager
from app.core.transformer import TransformerLanguageModel
from app.api.schemas import (
    AttentionVisualizeRequest,
    CorpusUploadRequest,
    GenerateTextRequest,
    NextTokenPredictRequest,
    TokenizerDecodeRequest,
    TokenizerEncodeRequest,
    TrainStartRequest,
)


def _resolve_tokenizer(
    corpus_id: str,
    experiment_id: Optional[str],
    lowercase: bool,
    base_dir: Optional[Path] = None,
) -> RegexTokenizer:
    if experiment_id:
        exp_dir = get_experiment_dir(experiment_id, base_dir=base_dir)
        vocab_path = exp_dir / "vocabulary.json"
        if not vocab_path.exists():
            raise HTTPException(status_code=404, detail=f"Vocabulary for experiment '{experiment_id}' not found.")
        return RegexTokenizer.load_vocabulary(vocab_path)

    bundle = prepare_datasets(corpus_id=corpus_id, lowercase=lowercase)
    return bundle["tokenizer"]


def _resolve_model(
    experiment_id: Optional[str],
    corpus_id: str,
    base_dir: Optional[Path] = None,
) -> tuple[Optional[str], TransformerLanguageModel]:
    if experiment_id:
        try:
            resolved_id, model, _, _, _ = load_experiment_bundle(
                experiment_id=experiment_id,
                prefer_best=True,
                base_dir=base_dir,
            )
            return resolved_id, model
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # If an experiment already exists and no explicit corpus override was requested, inspect the latest trained model;
    # otherwise construct an untrained PyTorch model with exact architectural dimensions for the corpus vocab.
    experiments = list_experiments(base_dir=base_dir)
    if experiments and corpus_id == "shakespeare":
        for exp in experiments:
            if exp.get("has_best_checkpoint"):
                try:
                    resolved_id, model, _, _, _ = load_experiment_bundle(
                        experiment_id=str(exp["experiment_id"]),
                        prefer_best=True,
                        base_dir=base_dir,
                    )
                    return resolved_id, model
                except Exception:
                    pass

    bundle = prepare_datasets(corpus_id=corpus_id)
    tok: RegexTokenizer = bundle["tokenizer"]
    cfg = ModelConfig(vocab_size=tok.vocab_size)
    return None, TransformerLanguageModel(cfg)


def create_api_router(training_manager: TrainingManager, base_dir: Optional[Path] = None) -> APIRouter:
    router = APIRouter()

    @router.get("/api/health")
    async def health_check() -> dict:
        device = get_device()
        return {
            "status": "healthy",
            "pytorch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": str(device),
            "training_active": training_manager.is_running(),
        }

    @router.get("/api/dashboard/overview")
    async def dashboard_overview(
        corpus_id: str = Query(default="shakespeare"),
        experiment_id: Optional[str] = Query(default=None),
    ) -> dict:
        experiments = list_experiments(base_dir=base_dir)
        train_status = training_manager.get_status()

        target_exp: Optional[dict] = None
        if experiment_id:
            target_exp = next((e for e in experiments if e.get("experiment_id") == experiment_id), None)
        elif experiments:
            target_exp = experiments[0]

        if target_exp is not None:
            eval_data = load_json(get_experiment_dir(str(target_exp["experiment_id"]), base_dir=base_dir) / "evaluation.json")
            history = load_json(get_experiment_dir(str(target_exp["experiment_id"]), base_dir=base_dir) / "history.json") or []
            return {
                "backend_status": "online",
                "model_status": train_status["status"] if training_manager.is_running() and train_status.get("experiment_id") == target_exp["experiment_id"] else target_exp.get("status", "ready"),
                "active_experiment_id": target_exp.get("experiment_id"),
                "corpus_id": target_exp.get("corpus_id"),
                "vocab_size": target_exp.get("vocab_size"),
                "training_samples": target_exp.get("train_samples"),
                "validation_samples": target_exp.get("val_samples"),
                "test_samples": target_exp.get("test_samples"),
                "total_parameters": target_exp.get("total_parameters"),
                "epochs_completed": target_exp.get("epochs_completed", 0),
                "current_training_loss": target_exp.get("latest_train_loss"),
                "validation_loss": target_exp.get("latest_val_loss"),
                "perplexity": eval_data.get("perplexity") if isinstance(eval_data, dict) else target_exp.get("latest_perplexity"),
                "top1_accuracy": eval_data.get("top1_accuracy") if isinstance(eval_data, dict) else target_exp.get("latest_top1_accuracy"),
                "top5_accuracy": eval_data.get("top5_accuracy") if isinstance(eval_data, dict) else target_exp.get("latest_top5_accuracy"),
                "training_active": training_manager.is_running(),
                "recent_history": history[-15:] if isinstance(history, list) else [],
                "recent_experiments": experiments[:10],
            }

        # No experiments trained yet: compute real baseline stats from corpus + PyTorch model
        try:
            bundle = prepare_datasets(corpus_id=corpus_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        tok: RegexTokenizer = bundle["tokenizer"]
        model = TransformerLanguageModel(ModelConfig(vocab_size=tok.vocab_size))
        params = model.count_parameters()["total_parameters"]
        return {
            "backend_status": "online",
            "model_status": "untrained",
            "active_experiment_id": None,
            "corpus_id": corpus_id,
            "vocab_size": tok.vocab_size,
            "training_samples": len(bundle["train_dataset"]),
            "validation_samples": len(bundle["val_dataset"]),
            "test_samples": len(bundle["test_dataset"]),
            "total_parameters": params,
            "epochs_completed": 0,
            "current_training_loss": None,
            "validation_loss": None,
            "perplexity": None,
            "top1_accuracy": None,
            "top5_accuracy": None,
            "training_active": training_manager.is_running(),
            "recent_history": [],
            "recent_experiments": [],
        }

    @router.get("/api/dataset/corpora")
    async def get_corpora() -> dict:
        return {"corpora": list_available_corpora()}

    @router.post("/api/dataset/upload")
    async def upload_dataset(
        request: Request,
        name: Optional[str] = Form(default=None),
        file: Optional[UploadFile] = File(default=None),
    ) -> dict:
        content_type = request.headers.get("content-type", "")
        if "application/json" in content_type:
            raw_body = await request.json()
            parsed = CorpusUploadRequest(**raw_body)
            corpus_name = parsed.name
            corpus_content = parsed.content
        elif file is not None:
            raw_bytes = await file.read()
            try:
                corpus_content = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise HTTPException(status_code=400, detail="Uploaded file must be UTF-8 encoded text.") from exc
            corpus_name = name or Path(file.filename or "uploaded_corpus").stem
        else:
            raise HTTPException(status_code=400, detail="Provide JSON {name, content} or a multipart file upload.")

        try:
            corpus_id = save_custom_corpus(corpus_name, corpus_content)
            stats = build_dataset_statistics(corpus_id=corpus_id, seq_len=32, stride=1)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {"corpus_id": corpus_id, "statistics": stats}

    @router.get("/api/dataset/statistics")
    async def dataset_statistics(
        corpus_id: str = Query(default="shakespeare"),
        seq_len: int = Query(default=32, ge=2, le=32),
        stride: int = Query(default=1, ge=1, le=32),
        lowercase: bool = Query(default=True),
    ) -> dict:
        try:
            return build_dataset_statistics(
                corpus_id=corpus_id,
                seq_len=seq_len,
                stride=stride,
                lowercase=lowercase,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/api/tokenizer/vocabulary")
    async def tokenizer_vocabulary(
        corpus_id: str = Query(default="shakespeare"),
        experiment_id: Optional[str] = Query(default=None),
        lowercase: bool = Query(default=True),
        limit: int = Query(default=200, ge=10, le=2000),
    ) -> dict:
        try:
            tokenizer = _resolve_tokenizer(corpus_id, experiment_id, lowercase, base_dir=base_dir)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        stats = tokenizer.get_statistics()
        entries = [
            {
                "id": tid,
                "token": tok,
                "frequency": tokenizer.token_frequencies.get(tok, 0),
                "is_special": tid < 4,
            }
            for tok, tid in sorted(tokenizer.token_to_id.items(), key=lambda item: item[1])[:limit]
        ]
        return {
            "corpus_id": corpus_id,
            "experiment_id": experiment_id,
            "statistics": stats,
            "entries": entries,
        }

    @router.post("/api/tokenizer/encode")
    async def tokenizer_encode(payload: TokenizerEncodeRequest) -> dict:
        try:
            tokenizer = _resolve_tokenizer(
                payload.corpus_id,
                payload.experiment_id,
                payload.lowercase,
                base_dir=base_dir,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        inspection = tokenizer.inspect(payload.text)
        encoded_ids = tokenizer.encode(payload.text, add_bos=payload.add_bos, add_eos=payload.add_eos)
        return {
            **inspection,
            "encoded_ids_with_special": encoded_ids,
            "vocab_size": tokenizer.vocab_size,
        }

    @router.post("/api/tokenizer/decode")
    async def tokenizer_decode(payload: TokenizerDecodeRequest) -> dict:
        try:
            tokenizer = _resolve_tokenizer(
                payload.corpus_id,
                payload.experiment_id,
                payload.lowercase,
                base_dir=base_dir,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        decoded = tokenizer.decode(payload.token_ids, skip_special_tokens=payload.skip_special_tokens)
        tokens = [tokenizer.id_to_token.get(i, "<unk>") for i in payload.token_ids]
        return {
            "token_ids": payload.token_ids,
            "tokens": tokens,
            "decoded_text": decoded,
        }

    @router.get("/api/model/architecture")
    async def model_architecture(
        experiment_id: Optional[str] = Query(default=None),
        corpus_id: str = Query(default="shakespeare"),
    ) -> dict:
        resolved_id, model = _resolve_model(experiment_id, corpus_id, base_dir=base_dir)
        details = model.get_architecture_details()
        details["experiment_id"] = resolved_id
        return details

    @router.get("/api/model/parameters")
    async def model_parameters(
        experiment_id: Optional[str] = Query(default=None),
        corpus_id: str = Query(default="shakespeare"),
    ) -> dict:
        resolved_id, model = _resolve_model(experiment_id, corpus_id, base_dir=base_dir)
        params = model.count_parameters()
        params["experiment_id"] = resolved_id
        params["config"] = model.config.to_dict()
        return params

    @router.post("/api/train/start")
    async def train_start(payload: TrainStartRequest) -> dict:
        try:
            loop = asyncio.get_running_loop()
            cfg = TrainingConfig(
                corpus_id=payload.corpus_id,
                epochs=payload.epochs,
                batch_size=payload.batch_size,
                learning_rate=payload.learning_rate,
                weight_decay=payload.weight_decay,
                seq_len=payload.seq_len,
                stride=payload.stride,
                grad_clip=payload.grad_clip,
                early_stopping_patience=payload.early_stopping_patience,
                lowercase=payload.lowercase,
                seed=payload.seed,
                dropout=payload.dropout,
            )
            experiment_id = training_manager.start_training(cfg, loop=loop)
            return {
                "experiment_id": experiment_id,
                "status": training_manager.get_status(),
            }
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/train/stop")
    async def train_stop() -> dict:
        return training_manager.stop_training()

    @router.get("/api/train/status")
    async def train_status() -> dict:
        return training_manager.get_status()

    @router.get("/api/train/history")
    async def train_history(experiment_id: Optional[str] = Query(default=None)) -> dict:
        history = training_manager.get_history(experiment_id=experiment_id)
        return {
            "experiment_id": experiment_id or training_manager.get_status().get("experiment_id"),
            "history": history,
        }

    @router.get("/api/evaluate")
    async def evaluate_endpoint(
        experiment_id: Optional[str] = Query(default=None),
        force_recompute: bool = Query(default=False),
    ) -> dict:
        try:
            return evaluate_experiment(
                experiment_id=experiment_id,
                force_recompute=force_recompute,
                base_dir=base_dir,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/predict/next-token")
    async def predict_next_token(payload: NextTokenPredictRequest) -> dict:
        try:
            return predict_next_token_for_experiment(
                prompt=payload.prompt,
                experiment_id=payload.experiment_id,
                strategy=payload.strategy,
                temperature=payload.temperature,
                top_k=payload.top_k,
                base_dir=base_dir,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/generate")
    async def generate_text(payload: GenerateTextRequest) -> dict:
        try:
            return generate_text_for_experiment(
                prompt=payload.prompt,
                experiment_id=payload.experiment_id,
                max_new_tokens=payload.max_new_tokens,
                strategy=payload.strategy,
                temperature=payload.temperature,
                top_k=payload.top_k,
                base_dir=base_dir,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/attention/visualize")
    async def attention_visualize(payload: AttentionVisualizeRequest) -> dict:
        try:
            return visualize_attention_for_experiment(
                prompt=payload.prompt,
                experiment_id=payload.experiment_id,
                base_dir=base_dir,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/experiments")
    async def get_experiments() -> dict:
        return {"experiments": list_experiments(base_dir=base_dir)}

    @router.websocket("/ws/training/{experiment_id}")
    async def websocket_training(websocket: WebSocket, experiment_id: str) -> None:
        await websocket.accept()
        loop = asyncio.get_running_loop()
        queue = training_manager.subscribe(experiment_id, loop)
        try:
            await websocket.send_json(
                {
                    "type": "snapshot",
                    "experiment_id": experiment_id,
                    "status": training_manager.get_status(),
                    "history": training_manager.get_history(
                        None if experiment_id == "*" else experiment_id
                    ),
                }
            )
            receive_task = asyncio.create_task(websocket.receive())
            queue_task = asyncio.create_task(queue.get())
            try:
                while True:
                    done, _ = await asyncio.wait(
                        {receive_task, queue_task},
                        timeout=15.0,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if receive_task in done:
                        msg = receive_task.result()
                        if msg.get("type") == "websocket.disconnect":
                            break
                        receive_task = asyncio.create_task(websocket.receive())

                    if queue_task in done:
                        event = queue_task.result()
                        await websocket.send_json(event)
                        queue_task = asyncio.create_task(queue.get())
                    elif not done:
                        await websocket.send_json(
                            {
                                "type": "heartbeat",
                                "status": training_manager.get_status(),
                            }
                        )
            finally:
                receive_task.cancel()
                queue_task.cancel()
        except WebSocketDisconnect:
            pass
        finally:
            training_manager.unsubscribe(experiment_id, queue)

    return router
