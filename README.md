# Transformer Intelligence Studio

**Self-Attention Based Next-Token Prediction & Language Modeling Platform**

Transformer Intelligence Studio is an interactive deep learning research and educational platform that demonstrates how a decoder-only autoregressive Transformer processes text, learns contextual representations, computes manual causal multi-head self-attention, and generates text one token at a time.

Every loss curve, evaluation metric, probability distribution, generated sequence, and attention heatmap is computed directly by live PyTorch tensor operations—nothing is simulated or hardcoded.

---

## Architecture Specifications

| Parameter | Value |
| --- | --- |
| Model Type | Decoder-Only Autoregressive Transformer |
| Embedding Dimension (`d_model`) | `128` |
| Attention Heads (`n_heads`) | `4` |
| Head Dimension (`d_head`) | `32` |
| Transformer Blocks (`n_layers`) | `2` |
| Feed-Forward Dimension (`d_ff`) | `512` |
| Maximum Sequence Length (`max_seq_len`) | `32` |
| Positional Encoding | Sinusoidal (`sin` / `cos` buffer) |
| Normalization | Pre-LayerNorm (`LayerNorm` before Attention & FFN, plus Final `LayerNorm`) |
| Activation | `GELU` |
| Optimizer | `AdamW` with decoupled weight decay & gradient norm clipping |
| Loss Function | Cross-Entropy Loss (`F.cross_entropy`) |
| Self-Attention | Manual PyTorch implementation (`Q = XWq`, `K = XWk`, `V = XWv`, causal `-inf` upper-triangular mask) |

---

## Project Structure

```text
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── routes.py            # FastAPI REST & WebSocket endpoints
│   │   │   └── schemas.py           # Pydantic request validation schemas
│   │   ├── core/
│   │   │   ├── dataset.py           # Corpora, deterministic splits, sliding-window Dataset
│   │   │   ├── evaluator.py         # Held-out test evaluation (PPL, Top-1/3/5 accuracy)
│   │   │   ├── inference.py         # Next-token prediction, generation trace, attention extraction
│   │   │   ├── storage.py           # Checkpoint, vocabulary, config, and experiment persistence
│   │   │   ├── tokenizer.py         # Custom regex tokenizer & vocabulary inspector
│   │   │   ├── trainer.py           # Thread-safe async PyTorch trainer & WS telemetry
│   │   │   └── transformer.py       # Modular PyTorch Transformer & ManualMultiHeadAttention
│   │   ├── data/corpora/            # Built-in Shakespeare, TinyStories, and AI/Science corpora
│   │   ├── config.py                # ModelConfig & storage paths
│   │   └── main.py                  # FastAPI entrypoint
│   ├── tests/                       # Comprehensive Pytest + TestClient test suite
│   └── requirements.txt
└── frontend/
    ├── src/
    │   ├── api/client.ts            # Typed REST & WebSocket client
    │   ├── components/              # Layout, MetricCard, StatusBadge
    │   ├── pages/                   # All 9 interactive research modules
    │   └── __tests__/               # Vitest + React Testing Library tests
    ├── package.json
    └── vite.config.ts
```

---

## Core Modules

1. **Main Dashboard**: Live overview of vocabulary size, train/val/test samples, total parameters, epochs, training/validation loss, perplexity, Top-1/Top-5 accuracy, and persisted experiment history.
2. **Dataset & Tokenizer Studio**: Corpus selector (`shakespeare`, `tinystories`, `ai_science`, `combined`, custom uploads), deterministic split visualization, token frequency charts, interactive regex tokenizer inspector, and `+1` shifted sliding-window previews.
3. **Transformer Architecture Studio**: Clickable layer-by-layer model diagram reflecting live PyTorch parameter counts, tensor shapes, equations, and module explanations.
4. **Self-Attention Visualization**: Real attention weight heatmaps per block and head (or head-averaged), causal mask (`0.000` on future tokens), Token Focus Inspector, and per-token `‖Q‖₂`, `‖K‖₂`, `‖V‖₂` norms.
5. **Model Training Center**: Asynchronous PyTorch `AdamW` training with configurable hyperparameters, early stopping, gradient clipping, checkpoint persistence, and WebSocket live telemetry.
6. **Model Evaluation**: Held-out test set Cross-Entropy loss, perplexity, Top-1/3/5 comparison chart, expected vs. predicted token examples, and misprediction analysis.
7. **Next-Token Prediction Playground**: Interactive prompt editor showing raw logits, probabilities, rankings, greedy vs. temperature (`0.1–2.0`) + Top-K decoding, and one-click token appending.
8. **Generation Workspace**: Autoregressive generation with incremental token display and full step-by-step decoding trace (context window, probabilities, alternative candidates, step latency).
9. **Research Handbook**: 18 interactive educational chapters covering language modeling, tokenization, self-attention, causal masking, optimization, and sampling, including a live Temperature Softmax explorer.

---

## Setup & Running Locally

### 1. Backend (FastAPI + PyTorch)

```powershell
cd backend
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

API interactive docs are available at `http://127.0.0.1:8000/docs`.

### 2. Frontend (React 18 + Vite + TypeScript)

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173` in your browser (Vite proxies `/api/*` and `/ws/*` to `http://127.0.0.1:8000`).

---

## Running Automated Tests

### Backend Tests (Pytest + FastAPI TestClient)

```powershell
cd backend
pytest -v
```

### Frontend Tests & TypeScript Build (Vitest + Vite)

```powershell
cd frontend
npm test
npm run build
```

---

## Persistence & Anti-Leakage Guarantees

- **Zero Data Leakage**: Text is split deterministically into train / validation / test segments *before* vocabulary construction and *before* sliding-window generation. Vocabulary is fitted exclusively on training text.
- **Isolated Experiments**: Every training run persists to its own timestamped directory (`backend/storage/experiments/<experiment_id>/`) containing `vocabulary.json`, `config.json`, `checkpoint_best.pt`, `checkpoint_last.pt`, `history.json`, `evaluation.json`, and `metadata.json`.
