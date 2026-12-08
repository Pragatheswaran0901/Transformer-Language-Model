import React, { useMemo, useState } from "react";
import { BookOpen, Search } from "lucide-react";

interface HandbookTopic {
  id: number;
  title: string;
  category: string;
  equation: string;
  summary: string;
  studioNote: string;
}

const HANDBOOK_TOPICS: HandbookTopic[] = [
  {
    id: 1,
    title: "Language Models",
    category: "Foundations",
    equation: "P(w_1, ..., w_T) = Π_{t=1..T} P(w_t | w_1, ..., w_{t-1})",
    summary:
      "Autoregressive language models factorize the joint probability of a sequence into sequential next-token conditional probabilities.",
    studioNote: "Implemented by shifting target sequences by exactly +1 token in SlidingWindowDataset.",
  },
  {
    id: 2,
    title: "Tokenization",
    category: "Preprocessing",
    equation: "text -> [t_1, t_2, ..., t_n] -> [id_1, id_2, ..., id_n]",
    summary:
      "Tokenizers segment raw text into discrete vocabulary units and map them to integer IDs, handling unknown words via <unk>.",
    studioNote: "RegexTokenizer builds its vocabulary strictly from the training split to prevent data leakage.",
  },
  {
    id: 3,
    title: "Embeddings",
    category: "Representations",
    equation: "E(x) = W_embed[x] * √d_model,  W_embed ∈ ℝ^{V × 128}",
    summary:
      "Embedding layers convert discrete token IDs into dense 128-dimensional continuous vectors where semantic similarity becomes geometric proximity.",
    studioNote: "TokenEmbedding scales vectors by √128 before adding positional encodings.",
  },
  {
    id: 4,
    title: "Positional Encoding",
    category: "Representations",
    equation: "PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(pos / 10000^(2i/d))",
    summary:
      "Because self-attention processes all tokens in parallel without recurrence, sinusoidal waves inject absolute and relative token order.",
    studioNote: "Stored as a fixed (non-learnable) buffer up to max_seq_len = 32.",
  },
  {
    id: 5,
    title: "Self-Attention",
    category: "Attention",
    equation: "y_i = Σ_{j ≤ i} α_{ij} v_j",
    summary:
      "Each token computes a weighted combination of past token representations, dynamically routing relevant context regardless of distance.",
    studioNote: "Explore live attention weights in the Self-Attention Visualization module.",
  },
  {
    id: 6,
    title: "Query, Key, and Value",
    category: "Attention",
    equation: "Q = X W_q,   K = X W_k,   V = X W_v",
    summary:
      "Three learned linear projections separate what a token searches for (Query), what it advertises (Key), and what content it transmits (Value).",
    studioNote: "Inspect per-token ‖Q‖₂, ‖K‖₂, and ‖V‖₂ norms per head in Self-Attention.",
  },
  {
    id: 7,
    title: "Scaled Dot-Product Attention",
    category: "Attention",
    equation: "Attention(Q, K, V) = softmax((Q K^T / √d_k) + M) V",
    summary:
      "Dividing dot products by √d_k = √32 prevents large magnitudes from saturating softmax into vanishing-gradient regimes.",
    studioNote: "Computed explicitly in ManualMultiHeadAttention without nn.MultiheadAttention.",
  },
  {
    id: 8,
    title: "Multi-Head Attention",
    category: "Attention",
    equation: "MHA(X) = Concat(head_1, ..., head_4) W_o",
    summary:
      "Splitting d_model=128 into 4 parallel heads of d_k=32 lets the model simultaneously track syntax, local phrasing, and punctuation.",
    studioNote: "Switch between Average and Heads H1–H4 in the Attention Heatmap.",
  },
  {
    id: 9,
    title: "Causal Masking",
    category: "Attention",
    equation: "M_{ij} = -∞ if j > i else 0  ⇒  softmax(S + M)_{ij} = 0 for j > i",
    summary:
      "An upper-triangular mask guarantees autoregressive integrity: token t can never attend to future tokens t+1, t+2, ...",
    studioNote: "Verified automatically by our causal isolation unit tests and shown as 0 in heatmaps.",
  },
  {
    id: 10,
    title: "Residual Connections",
    category: "Architecture",
    equation: "x_{l+1} = x_l + Sublayer(LayerNorm(x_l))",
    summary:
      "Skip connections provide an unimpeded gradient path during backpropagation and allow blocks to learn incremental refinements.",
    studioNote: "Applied around both Multi-Head Attention and the Feed-Forward Network.",
  },
  {
    id: 11,
    title: "Layer Normalization",
    category: "Architecture",
    equation: "LN(x) = ((x - μ) / √(σ² + ε)) ⊙ γ + β",
    summary:
      "Pre-LayerNorm normalizes activations across the 128 feature dimensions before each sublayer, stabilizing optimization.",
    studioNote: "Two LayerNorms per block plus a final LayerNorm before the LM head.",
  },
  {
    id: 12,
    title: "Feed-Forward Networks",
    category: "Architecture",
    equation: "FFN(x) = W_2 · GELU(W_1 x + b_1) + b_2   (128 → 512 → 128)",
    summary:
      "Applies position-wise non-linear feature expansion with GELU activation to process information gathered by attention.",
    studioNote: "Expands 4× from d_model=128 to d_ff=512 and projects back to 128.",
  },
  {
    id: 13,
    title: "Cross-Entropy Loss",
    category: "Optimization",
    equation: "L = - (1/N) Σ log P(y_t | x_{≤t})",
    summary:
      "Penalizes low predicted probability on the true next token, driving model logits toward the empirical token distribution.",
    studioNote: "Computed across every non-padded token position in the training batch.",
  },
  {
    id: 14,
    title: "Perplexity",
    category: "Evaluation",
    equation: "PPL = exp(CrossEntropyLoss)",
    summary:
      "Represents the effective branching factor—how many equally likely tokens the model is choosing among at each step.",
    studioNote: "Lower perplexity on the held-out test set means stronger generalization.",
  },
  {
    id: 15,
    title: "AdamW Optimizer",
    category: "Optimization",
    equation: "θ_{t+1} = θ_t - η (m̂_t / (√v̂_t + ε) + λ θ_t)",
    summary:
      "Combines adaptive per-parameter learning rates with decoupled weight decay regularization and gradient norm clipping.",
    studioNote: "Configured in the Training Center with adjustable LR, weight decay, and grad clip.",
  },
  {
    id: 16,
    title: "Autoregressive Generation",
    category: "Inference",
    equation: "x_{t+1} ~ P(· | x_{max(1, t-31) .. t})",
    summary:
      "Generates text one token at a time, feeding each newly chosen token back into the sliding context window.",
    studioNote: "Observed step-by-step in the Generation Workspace trace table.",
  },
  {
    id: 17,
    title: "Temperature Sampling",
    category: "Inference",
    equation: "P_T(i) = exp(z_i / T) / Σ_j exp(z_j / T)",
    summary:
      "Temperatures T < 1 sharpen high-probability tokens (confident), whereas T > 1 flatten logits for greater diversity.",
    studioNote: "Test this live below using the Interactive Temperature Softmax Explorer.",
  },
  {
    id: 18,
    title: "Top-K Sampling",
    category: "Inference",
    equation: "Mask all logits outside top-K, then re-normalize via softmax",
    summary:
      "Truncates the long tail of implausible tokens before sampling, balancing coherence with variety.",
    studioNote: "Configurable in both Next-Token Playground and Generation Workspace.",
  },
];

export const ResearchHandbookPage: React.FC = () => {
  const [query, setQuery] = useState("");
  const [simTemp, setSimTemp] = useState(1.0);
  const sampleLogits = [
    { token: "watch", logit: 4.2 },
    { token: "above", logit: 3.1 },
    { token: "silent", logit: 2.0 },
    { token: "bright", logit: 0.9 },
  ];

  const filteredTopics = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return HANDBOOK_TOPICS;
    return HANDBOOK_TOPICS.filter(
      (t) =>
        t.title.toLowerCase().includes(q) ||
        t.category.toLowerCase().includes(q) ||
        t.summary.toLowerCase().includes(q)
    );
  }, [query]);

  const expScores = sampleLogits.map((item) => Math.exp(item.logit / simTemp));
  const sumExp = expScores.reduce((acc, v) => acc + v, 0);

  return (
    <div className="space-y-6">
      <div className="glass-card flex flex-wrap items-center justify-between gap-4 rounded-xl p-5">
        <div>
          <h3 className="flex items-center gap-2 text-base font-semibold text-slate-100">
            <BookOpen className="h-4 w-4 text-cyan-400" />
            Transformer Research & Mathematics Handbook
          </h3>
          <p className="text-xs text-slate-400">
            18 core concepts powering Transformer Intelligence Studio, with exact equations and studio mappings.
          </p>
        </div>

        <div className="relative w-full sm:w-72">
          <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter topics (e.g. causal, AdamW)..."
            className="w-full rounded-lg border border-slate-700 bg-navyPanel py-2 pl-9 pr-3 text-xs text-slate-100 focus:border-cyan-500/50 focus:outline-none"
          />
        </div>
      </div>

      {/* Interactive Temperature Softmax Demo */}
      <div className="glass-card rounded-xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h4 className="text-sm font-semibold text-slate-100">
              Interactive Softmax & Temperature Explorer
            </h4>
            <p className="text-xs text-slate-400">
              Adjust temperature T to observe how logit scaling reshapes candidate probabilities.
            </p>
          </div>
          <div className="flex items-center gap-3 text-xs">
            <span className="font-mono text-cyan-300">T = {simTemp.toFixed(1)}</span>
            <input
              type="range"
              min={0.1}
              max={2.0}
              step={0.1}
              value={simTemp}
              onChange={(e) => setSimTemp(Number(e.target.value))}
              className="w-40 accent-cyan-400"
            />
          </div>
        </div>
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-4">
          {sampleLogits.map((item, idx) => {
            const prob = (expScores[idx] / sumExp) * 100;
            return (
              <div key={item.token} className="rounded-lg border border-slate-800 bg-navyPanel/70 p-3 text-xs">
                <div className="flex justify-between font-mono">
                  <span className="text-slate-200">{item.token}</span>
                  <span className="text-slate-400">z={item.logit}</span>
                </div>
                <div className="mt-2 h-2 overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-violet-500 transition-all"
                    style={{ width: `${prob}%` }}
                  />
                </div>
                <div className="mt-1 font-mono text-cyan-300">{prob.toFixed(1)}%</div>
              </div>
            );
          })}
        </div>
      </div>

      {/* 18 Topic Cards */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {filteredTopics.map((topic) => (
          <article key={topic.id} className="glass-card rounded-xl p-5">
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono text-xs text-cyan-400">
                {String(topic.id).padStart(2, "0")} · {topic.category}
              </span>
            </div>
            <h4 className="mt-1 text-base font-semibold text-slate-100">{topic.title}</h4>
            <pre className="mt-2.5 overflow-x-auto rounded-lg border border-slate-800 bg-charcoal p-2.5 font-mono text-[11px] text-violet-300">
              {topic.equation}
            </pre>
            <p className="mt-3 text-xs leading-relaxed text-slate-300">{topic.summary}</p>
            <p className="mt-2 border-t border-slate-800/80 pt-2 text-[11px] text-cyan-300/90">
              Studio Implementation: {topic.studioNote}
            </p>
          </article>
        ))}
      </div>
    </div>
  );
};
