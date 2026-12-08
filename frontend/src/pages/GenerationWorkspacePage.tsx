import React, { useEffect, useState } from "react";
import { Info, Sparkles } from "lucide-react";
import { apiClient } from "../api/client";
import type { GenerateResponse } from "../types/api";

interface GenerationWorkspacePageProps {
  selectedExperimentId: string | null;
}

export const GenerationWorkspacePage: React.FC<GenerationWorkspacePageProps> = ({
  selectedExperimentId,
}) => {
  const [prompt, setPrompt] = useState("the stars keep watch");
  const [maxNewTokens, setMaxNewTokens] = useState(20);
  const [strategy, setStrategy] = useState<"greedy" | "sampling">("sampling");
  const [temperature, setTemperature] = useState(0.8);
  const [topK, setTopK] = useState(10);

  const [result, setResult] = useState<GenerateResponse | null>(null);
  const [revealedCount, setRevealedCount] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!result) return;
    if (revealedCount >= result.generated_tokens.length) return;
    const timer = window.setTimeout(() => {
      setRevealedCount((c) => c + 1);
    }, 65);
    return () => window.clearTimeout(timer);
  }, [result, revealedCount]);

  const handleGenerate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!prompt.trim()) return;
    setLoading(true);
    setError(null);
    setResult(null);
    setRevealedCount(0);
    try {
      const res = await apiClient.generateText({
        prompt,
        experiment_id: selectedExperimentId,
        max_new_tokens: maxNewTokens,
        strategy,
        temperature,
        top_k: topK,
      });
      setResult(res);
      setRevealedCount(0);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Train an experiment first before generating text."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex items-start gap-3 rounded-xl border border-cyan-500/20 bg-cyan-500/5 p-4 text-xs text-slate-300">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-cyan-400" />
        <p>
          <strong>Educational Language Model:</strong> This decoder-only Transformer (128d, 2 layers, 32-token context window) learns patterns solely from the selected training corpus and demonstrates autoregressive generation mechanics rather than general-purpose LLM capabilities.
        </p>
      </div>

      <form onSubmit={handleGenerate} className="glass-card rounded-xl p-5">
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="lg:col-span-6">
            <label className="mb-1.5 block text-xs font-medium text-slate-300">Seed Prompt</label>
            <textarea
              rows={3}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-navyPanel p-3 font-mono text-sm text-slate-100"
            />
          </div>

          <div className="grid grid-cols-2 gap-3 lg:col-span-6">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Max New Tokens ({maxNewTokens})
              </label>
              <input
                type="range"
                min={1}
                max={64}
                value={maxNewTokens}
                onChange={(e) => setMaxNewTokens(Number(e.target.value))}
                className="mt-2 w-full accent-cyan-400"
              />
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">Strategy</label>
              <select
                value={strategy}
                onChange={(e) => setStrategy(e.target.value as "greedy" | "sampling")}
                className="w-full rounded-lg border border-slate-700 bg-navyPanel px-3 py-2 text-xs text-slate-100"
              >
                <option value="sampling">Temperature + Top-K Sampling</option>
                <option value="greedy">Greedy Decoding</option>
              </select>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Temperature ({temperature.toFixed(1)})
              </label>
              <input
                type="range"
                min={0.1}
                max={2.0}
                step={0.1}
                disabled={strategy === "greedy"}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="mt-2 w-full accent-violet-400 disabled:opacity-40"
              />
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">Top-K ({topK})</label>
              <input
                type="number"
                min={1}
                max={50}
                value={topK}
                onChange={(e) => setTopK(Math.max(1, Number(e.target.value)))}
                className="w-full rounded-lg border border-slate-700 bg-navyPanel px-3 py-2 text-xs text-slate-100"
              />
            </div>
          </div>
        </div>

        <div className="mt-4 flex items-center justify-between">
          <span className="text-xs text-slate-400">
            Sliding context window automatically clamps to max_seq_len = 32 tokens.
          </span>
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg bg-violet-600 px-4 py-2 text-xs font-semibold text-white hover:bg-violet-500 disabled:opacity-50"
          >
            <Sparkles className="h-4 w-4" />
            {loading ? "Generating..." : "Generate Autoregressively"}
          </button>
        </div>
      </form>

      {error && (
        <div className="glass-card rounded-xl border-amber-500/30 p-5 text-sm text-amber-300">
          {error}
        </div>
      )}

      {result && (
        <>
          <div className="glass-card rounded-xl p-5">
            <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
              <span>Incremental Autoregressive Output</span>
              <span className="font-mono">
                {result.trace.length} steps · {result.total_duration_ms.toFixed(1)} ms
              </span>
            </div>
            <div className="rounded-lg border border-slate-800 bg-charcoal p-4 font-mono text-sm leading-relaxed">
              <span className="text-slate-400">{result.prompt} </span>
              {result.generated_tokens.slice(0, revealedCount).map((tok, i) => (
                <span key={i} className="text-cyan-300">
                  {/^[.,!?;:%)\]}]$/.test(tok) ? tok : `${tok} `}
                </span>
              ))}
            </div>
          </div>

          <div className="glass-card rounded-xl p-5">
            <h4 className="mb-1 text-sm font-semibold text-slate-100">Token-by-Token Generation Trace</h4>
            <p className="mb-3 text-xs text-slate-400">
              Inspect the exact context window, chosen probability, alternatives, and timing at every decoding step.
            </p>
            <div className="max-h-80 overflow-y-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-navyPanel text-slate-400">
                  <tr>
                    <th className="px-2.5 py-2">Step</th>
                    <th className="px-2.5 py-2">Context Tail</th>
                    <th className="px-2.5 py-2">Selected</th>
                    <th className="px-2.5 py-2">Prob</th>
                    <th className="px-2.5 py-2">Alternative Candidates</th>
                    <th className="px-2.5 py-2">Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {result.trace.map((step) => (
                    <tr key={step.step}>
                      <td className="px-2.5 py-2 font-mono text-slate-400">#{step.step}</td>
                      <td className="max-w-[200px] truncate px-2.5 py-2 font-mono text-slate-300">
                        {step.context_tokens.slice(-6).join(" ")}
                      </td>
                      <td className="px-2.5 py-2 font-mono font-semibold text-cyan-300">
                        {step.selected_token}
                      </td>
                      <td className="px-2.5 py-2 font-mono text-emerald-300">
                        {(step.selected_probability * 100).toFixed(1)}%
                      </td>
                      <td className="px-2.5 py-2 font-mono text-[11px] text-slate-400">
                        {step.candidates
                          .slice(0, 3)
                          .map((c) => `${c.token}(${(c.probability * 100).toFixed(0)}%)`)
                          .join(", ")}
                      </td>
                      <td className="px-2.5 py-2 font-mono text-slate-400">
                        {step.duration_ms.toFixed(1)} ms
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
