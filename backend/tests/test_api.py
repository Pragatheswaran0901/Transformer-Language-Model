"""End-to-end FastAPI TestClient & WebSocket tests across all studio endpoints."""

from pathlib import Path
import time

from fastapi.testclient import TestClient

from app.main import create_app


def test_full_api_and_websocket_workflow(tmp_path: Path):
    app = create_app(storage_base_dir=tmp_path)
    client = TestClient(app)

    # 1. Health & Overview
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    overview = client.get("/api/dashboard/overview")
    assert overview.status_code == 200
    assert overview.json()["total_parameters"] > 0

    # 2. Dataset & Upload
    corpora = client.get("/api/dataset/corpora")
    assert corpora.status_code == 200
    ids = [c["id"] for c in corpora.json()["corpora"]]
    assert "shakespeare" in ids
    assert "tinystories" in ids
    assert "ai_science" in ids
    assert "combined" in ids

    synthetic_text = "\n".join(
        [
            "the quiet moon shines above the silver lake.",
            "birds sing softly among the tall green pines.",
            "scholars study attention weights inside neural layers.",
            "every token predicts the next token in sequence.",
            "gentle rain falls upon the garden flowers.",
            "wisdom grows when curiosity guides careful experiments.",
        ]
        * 4
    )
    upload = client.post(
        "/api/dataset/upload",
        json={"name": "test_synthetic", "content": synthetic_text},
    )
    assert upload.status_code == 200
    custom_corpus_id = upload.json()["corpus_id"]

    stats = client.get(f"/api/dataset/statistics?corpus_id={custom_corpus_id}&seq_len=8&stride=1")
    assert stats.status_code == 200
    assert stats.json()["splits"]["train"]["samples"] > 0

    # 3. Tokenizer endpoints
    enc = client.post(
        "/api/tokenizer/encode",
        json={"text": "The quiet moon!", "corpus_id": custom_corpus_id, "lowercase": True},
    )
    assert enc.status_code == 200
    token_ids = enc.json()["token_ids"]
    assert len(token_ids) == 4

    dec = client.post(
        "/api/tokenizer/decode",
        json={"token_ids": token_ids, "corpus_id": custom_corpus_id},
    )
    assert dec.status_code == 200
    assert "quiet" in dec.json()["decoded_text"]

    # 4. Architecture & Parameters
    arch = client.get(f"/api/model/architecture?corpus_id={custom_corpus_id}")
    assert arch.status_code == 200
    assert arch.json()["config"]["d_model"] == 128

    params = client.get(f"/api/model/parameters?corpus_id={custom_corpus_id}")
    assert params.status_code == 200
    assert params.json()["total_parameters"] > 0

    # 5. Start training + WebSocket check + wait for completion
    train_res = client.post(
        "/api/train/start",
        json={
            "corpus_id": custom_corpus_id,
            "epochs": 2,
            "batch_size": 8,
            "learning_rate": 0.002,
            "seq_len": 8,
            "early_stopping_patience": 2,
        },
    )
    assert train_res.status_code == 200
    exp_id = train_res.json()["experiment_id"]

    with client.websocket_connect(f"/ws/training/{exp_id}") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "snapshot"

    # Wait briefly for 2-epoch training on tiny synthetic corpus to complete
    for _ in range(60):
        st = client.get("/api/train/status").json()
        if st["status"] in ("completed", "stopped", "failed"):
            break
        time.sleep(0.1)

    final_status = client.get("/api/train/status").json()
    assert final_status["status"] == "completed"

    hist = client.get(f"/api/train/history?experiment_id={exp_id}")
    assert hist.status_code == 200
    assert len(hist.json()["history"]) == 2

    # 6. Evaluation
    ev = client.get(f"/api/evaluate?experiment_id={exp_id}")
    assert ev.status_code == 200
    assert ev.json()["perplexity"] >= 1.0

    # 7. Next-token prediction, Generation, Attention visualization
    pred = client.post(
        "/api/predict/next-token",
        json={"prompt": "the quiet moon", "experiment_id": exp_id, "strategy": "greedy", "top_k": 5},
    )
    assert pred.status_code == 200
    assert len(pred.json()["candidates"]) == 5

    gen = client.post(
        "/api/generate",
        json={"prompt": "the quiet moon", "experiment_id": exp_id, "max_new_tokens": 5},
    )
    assert gen.status_code == 200
    assert len(gen.json()["trace"]) >= 1

    attn = client.post(
        "/api/attention/visualize",
        json={"prompt": "the quiet moon shines", "experiment_id": exp_id},
    )
    assert attn.status_code == 200
    assert attn.json()["n_blocks"] == 2
    assert attn.json()["n_heads"] == 4

    # 8. Experiments list
    exps = client.get("/api/experiments")
    assert exps.status_code == 200
    assert any(e["experiment_id"] == exp_id for e in exps.json()["experiments"])

    from app.config import UPLOADS_DIR
    uploaded_file = UPLOADS_DIR / "test_synthetic.txt"
    if uploaded_file.exists():
        uploaded_file.unlink()
