import React, { useEffect, useState } from "react";
import { Eye, Lock, Sparkles } from "lucide-react";
import { apiClient } from "../api/client";
import type { AttentionVisualizeResponse } from "../types/api";

interface SelfAttentionPageProps {
  selectedExperimentId: string | null;
}

export const SelfAttentionPage: React.FC<SelfAttentionPageProps> = ({ selectedExperimentId }) => {
  const [prompt, setPrompt] = useState("the stars keep watch above the sleeping town");
  const [data, setData] = useState<AttentionVisualizeResponse | null>(null);
  const [blockIdx, setBlockIdx] = useState(0);
  const [headSelection, setHeadSelection] = useState<"avg" | number>("avg");
  const [selectedTokenIdx, setSelectedTokenIdx] = useState<number>(0);
  const [showMaskOverlay, setShowMaskOverlay] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runVisualization = async () => {
    if (!prompt.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await apiClient.visualizeAttention({
        prompt,
        experiment_id: selectedExperimentId,
      });
      setData(res);
      setBlockIdx(0);
      setSelectedTokenIdx(Math.max(0, res.tokens.length - 1));
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Train an experiment first to extract attention tensors."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (selectedExperimentId) {
      void runVisualization();
    }
  }, [selectedExperimentId]);

  const activeBlock = data?.blocks[blockIdx];
  const activeHead =
    activeBlock && typeof headSelection === "number" ? activeBlock.heads[headSelection] : null;
  const matrix: number[][] = activeBlock
    ? headSelection === "avg"
      ? activeBlock.average_weights
      : activeHead?.weights ?? activeBlock.average_weights
    : [];

  const causalMask = activeBlock?.causal_mask ?? [];
  const focusRow = matrix[selectedTokenIdx] ?? [];

  return (
    <div className="space-y-6">
      {/* Controls */}
      <div className="glass-card rounded-xl p-5">
        <div className="flex flex-col gap-3 md:flex-row">
          <input
            type="text"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Enter prompt to compute actual self-attention weights..."
            className="flex-1 rounded-lg border border-slate-700 bg-navyPanel px-3 py-2 text-sm text-slate-100 focus:border-cyan-500/50 focus:outline-none"
          />
          <button
            type="button"
            disabled={loading}
            onClick={() => void runVisualization()}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
          >
            <Eye className="h-4 w-4" />
            {loading ? "Extracting..." : "Inspect Attention"}
          </button>
        </div>

        {data && (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-4 border-t border-slate-800 pt-4 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-slate-400">Block:</span>
              {data.blocks.map((b) => (
                <button
                  key={b.block}
                  type="button"
                  onClick={() => setBlockIdx(b.block)}
                  className={`rounded-lg border px-2.5 py-1 font-medium ${
                    blockIdx === b.block
                      ? "border-cyan-500/50 bg-cyan-500/15 text-cyan-200"
                      : "border-slate-700 bg-navyPanel text-slate-300"
                  }`}
                >
                  Block {b.block + 1}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <span className="text-slate-400">Head:</span>
              <button
                type="button"
                onClick={() => setHeadSelection("avg")}
                className={`rounded-lg border px-2.5 py-1 font-medium ${
                  headSelection === "avg"
                    ? "border-violet-500/50 bg-violet-500/15 text-violet-200"
                    : "border-slate-700 bg-navyPanel text-slate-300"
                }`}
              >
                Average
              </button>
              {activeBlock?.heads.map((h) => (
                <button
                  key={h.head}
                  type="button"
                  onClick={() => setHeadSelection(h.head)}
                  className={`rounded-lg border px-2.5 py-1 font-mono ${
                    headSelection === h.head
                      ? "border-violet-500/50 bg-violet-500/15 text-violet-200"
                      : "border-slate-700 bg-navyPanel text-slate-300"
                  }`}
                >
                  H{h.head + 1}
                </button>
              ))}
            </div>

            <label className="flex cursor-pointer items-center gap-2 text-slate-300">
              <input
                type="checkbox"
                checked={showMaskOverlay}
                onChange={(e) => setShowMaskOverlay(e.target.checked)}
                className="accent-cyan-400"
              />
              Highlight Causal Mask (M = -∞)
            </label>
          </div>
        )}
      </div>

      {error && (
        <div className="glass-card rounded-xl border-amber-500/30 p-5 text-sm text-amber-300">
          {error}
        </div>
      )}

      {!data && !error && (
        <div className="glass-card rounded-xl p-8 text-center text-sm text-slate-400">
          Click <strong>Inspect Attention</strong> (with a trained checkpoint selected) to extract live PyTorch attention matrices.
        </div>
      )}

      {data && activeBlock && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Attention Heatmap */}
          <div className="glass-card overflow-x-auto rounded-xl p-5 lg:col-span-7">
            <div className="mb-3 flex items-center justify-between">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  Causal Self-Attention Heatmap (Query Row → Key Column)
                </h3>
                <p className="text-xs text-slate-400">
                  Upper triangle (j &gt; i) receives strict 0.000 attention probability via causal masking.
                </p>
              </div>
              <span className="font-mono text-xs text-cyan-300">
                {data.seq_len} × {data.seq_len}
              </span>
            </div>

            <table className="border-collapse text-[11px]">
              <thead>
                <tr>
                  <th className="p-1.5 text-left font-mono text-slate-500">Q \ K</th>
                  {data.tokens.map((tok, colIdx) => (
                    <th
                      key={colIdx}
                      className="max-w-[54px] truncate px-1.5 py-1 text-center font-mono text-slate-300"
                      title={`Key[${colIdx}]: ${tok}`}
                    >
                      {tok}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {data.tokens.map((rowTok, rowIdx) => {
                  const isFocused = rowIdx === selectedTokenIdx;
                  return (
                    <tr
                      key={rowIdx}
                      onClick={() => setSelectedTokenIdx(rowIdx)}
                      className={`cursor-pointer ${isFocused ? "ring-1 ring-cyan-400/60" : ""}`}
                    >
                      <td
                        className={`whitespace-nowrap px-2 py-1 font-mono font-semibold ${
                          isFocused ? "text-cyan-300" : "text-slate-300"
                        }`}
                      >
                        {rowTok}
                      </td>
                      {matrix[rowIdx]?.map((weight, colIdx) => {
                        const isMasked = causalMask[rowIdx]?.[colIdx] ?? colIdx > rowIdx;
                        const alpha = Math.min(0.95, Math.max(0.05, weight));
                        return (
                          <td
                            key={colIdx}
                            title={`Q(${rowTok}) -> K(${data.tokens[colIdx]}): ${weight.toFixed(4)}`}
                            style={{
                              backgroundColor: isMasked
                                ? showMaskOverlay
                                  ? "rgba(15, 23, 42, 0.9)"
                                  : "rgba(30, 41, 59, 0.35)"
                                : `rgba(34, 211, 238, ${alpha})`,
                            }}
                            className={`h-9 w-11 border border-slate-900/80 text-center font-mono ${
                              isMasked
                                ? "text-slate-600"
                                : weight > 0.45
                                ? "font-bold text-slate-950"
                                : "text-slate-200"
                            }`}
                          >
                            {isMasked ? (showMaskOverlay ? "0" : "0.00") : weight.toFixed(2)}
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Token Focus Inspector & Q/K/V Explanations */}
          <div className="space-y-6 lg:col-span-5">
            <div className="glass-card rounded-xl p-5">
              <h4 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
                <Sparkles className="h-4 w-4 text-cyan-400" />
                Token Focus Inspector
              </h4>
              <p className="mt-0.5 text-xs text-slate-400">
                Click any row in the heatmap or pick a query token below:
              </p>

              <div className="mt-3 flex flex-wrap gap-1.5">
                {data.tokens.map((tok, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => setSelectedTokenIdx(idx)}
                    className={`rounded-md border px-2 py-1 font-mono text-xs ${
                      selectedTokenIdx === idx
                        ? "border-cyan-400 bg-cyan-500/20 text-cyan-200"
                        : "border-slate-700 bg-navyPanel text-slate-300"
                    }`}
                  >
                    {idx}: {tok}
                  </button>
                ))}
              </div>

              <div className="mt-4 space-y-2">
                {data.tokens.map((keyTok, colIdx) => {
                  const weight = focusRow[colIdx] ?? 0;
                  const isFuture = colIdx > selectedTokenIdx;
                  return (
                    <div key={colIdx} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-mono text-slate-200">
                          {keyTok}
                          {isFuture && (
                            <span className="ml-2 inline-flex items-center gap-1 text-[10px] text-slate-500">
                              <Lock className="h-2.5 w-2.5" /> masked future
                            </span>
                          )}
                        </span>
                        <span className="font-mono text-cyan-300">{(weight * 100).toFixed(2)}%</span>
                      </div>
                      <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                        <div
                          className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-violet-500 transition-all"
                          style={{ width: `${Math.min(100, weight * 100)}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="glass-card rounded-xl p-5 text-xs">
              <h4 className="mb-2 text-sm font-semibold text-slate-100">
                Query / Key / Value Inspection
              </h4>
              <p className="mb-3 font-mono text-cyan-300">
                Attention(Q, K, V) = softmax((Q Kᵀ / √{data.d_head}) + M) V
              </p>
              {activeHead ? (
                <div className="mb-3 grid grid-cols-3 gap-2 rounded-lg border border-slate-800 bg-navyPanel/70 p-2.5 font-mono">
                  <div>
                    <span className="text-slate-400">‖Q‖₂</span>
                    <div className="text-cyan-300">{activeHead.q_norms[selectedTokenIdx]}</div>
                  </div>
                  <div>
                    <span className="text-slate-400">‖K‖₂</span>
                    <div className="text-violet-300">{activeHead.k_norms[selectedTokenIdx]}</div>
                  </div>
                  <div>
                    <span className="text-slate-400">‖V‖₂</span>
                    <div className="text-emerald-300">{activeHead.v_norms[selectedTokenIdx]}</div>
                  </div>
                </div>
              ) : (
                <p className="mb-3 text-slate-400">
                  Select a specific head (H1–H4) above to view exact per-token Q, K, V L2 vector norms.
                </p>
              )}
              <ul className="space-y-1.5 text-slate-300">
                <li>
                  <strong className="text-cyan-300">Query (Q):</strong> Encodes what contextual clue the selected token is requesting.
                </li>
                <li>
                  <strong className="text-violet-300">Key (K):</strong> Advertises what information each earlier token offers.
                </li>
                <li>
                  <strong className="text-emerald-300">Value (V):</strong> Supplies the weighted content summed into the next representation.
                </li>
              </ul>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
