import React, { useState } from "react";
import { ArrowRight, Plus, Terminal } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiClient } from "../api/client";
import type { NextTokenResponse } from "../types/api";

interface NextTokenPlaygroundPageProps {
  selectedExperimentId: string | null;
}

export const NextTokenPlaygroundPage: React.FC<NextTokenPlaygroundPageProps> = ({
  selectedExperimentId,
}) => {
  const [prompt, setPrompt] = useState("speak softly , friends , for");
  const [strategy, setStrategy] = useState<"greedy" | "sampling">("greedy");
  const [temperature, setTemperature] = useState(1.0);
  const [topK, setTopK] = useState(10);
  const [result, setResult] = useState<NextTokenResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const predict = async (targetPrompt = prompt) => {
    if (!targetPrompt.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await apiClient.predictNextToken({
        prompt: targetPrompt,
        experiment_id: selectedExperimentId,
        strategy,
        temperature,
        top_k: topK,
      });
      setResult(res);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Train an experiment first to run next-token prediction."
      );
    } finally {
      setLoading(false);
    }
  };

  const appendTokenAndPredict = async (token: string) => {
    const isPunct = /^[.,!?;:%)\]}]$/.test(token);
    const nextPrompt = isPunct ? `${prompt.trimEnd()}${token}` : `${prompt.trimEnd()} ${token}`;
    setPrompt(nextPrompt);
    await predict(nextPrompt);
  };

  const chartData =
    result?.candidates.map((c) => ({
      token: c.token,
      probability: Number((c.sampling_probability * 100).toFixed(2)),
      rawProb: Number((c.probability * 100).toFixed(2)),
    })) ?? [];

  return (
    <div className="space-y-6">
      <div className="glass-card rounded-xl p-5">
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="lg:col-span-6">
            <label className="mb-1.5 block text-xs font-medium text-slate-300">Prompt Context</label>
            <textarea
              rows={3}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-navyPanel p-3 font-mono text-sm text-slate-100 focus:border-cyan-500/50 focus:outline-none"
            />
          </div>

          <div className="grid grid-cols-2 gap-3 lg:col-span-6">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">Decoding Strategy</label>
              <select
                value={strategy}
                onChange={(e) => setStrategy(e.target.value as "greedy" | "sampling")}
                className="w-full rounded-lg border border-slate-700 bg-navyPanel px-3 py-2 text-xs text-slate-100"
              >
                <option value="greedy">Greedy (argmax)</option>
                <option value="sampling">Temperature + Top-K Sampling</option>
              </select>
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">Top-K Cutoff ({topK})</label>
              <input
                type="range"
                min={1}
                max={25}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="mt-2 w-full accent-violet-400"
              />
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
                className="mt-2 w-full accent-cyan-400 disabled:opacity-40"
              />
            </div>

            <div className="flex items-end">
              <button
                type="button"
                disabled={loading}
                onClick={() => void predict()}
                className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
              >
                <Terminal className="h-4 w-4" />
                {loading ? "Computing Logits..." : "Predict Next Token"}
              </button>
            </div>
          </div>
        </div>
      </div>

      {error && (
        <div className="glass-card rounded-xl border-amber-500/30 p-5 text-sm text-amber-300">
          {error}
        </div>
      )}

      {result && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="glass-card rounded-xl p-5 lg:col-span-6">
            <div className="mb-4 flex items-center justify-between">
              <div>
                <h4 className="text-sm font-semibold text-slate-100">Next-Token Probability Distribution</h4>
                <p className="text-xs text-slate-400">
                  Selected:{" "}
                  <span className="font-mono font-semibold text-cyan-300">{result.selected_token}</span>{" "}
                  ({(result.selected_probability * 100).toFixed(2)}%)
                </p>
              </div>
              <button
                type="button"
                onClick={() => void appendTokenAndPredict(result.selected_token)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25"
              >
                <Plus className="h-3.5 w-3.5" />
                Append &quot;{result.selected_token}&quot;
              </button>
            </div>

            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="token" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={11} />
                  <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: "12px" }} />
                  <Bar dataKey="probability" name="Active Prob (%)" fill="#22d3ee" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="glass-card rounded-xl p-5 lg:col-span-6">
            <h4 className="mb-1 text-sm font-semibold text-slate-100">Top-K Candidate Logits & Ranking</h4>
            <p className="mb-3 text-xs text-slate-400">
              Click any candidate row to append that token and recompute distributions.
            </p>
            <div className="max-h-72 overflow-y-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-navyPanel text-slate-400">
                  <tr>
                    <th className="px-2.5 py-2">Rank</th>
                    <th className="px-2.5 py-2">Token</th>
                    <th className="px-2.5 py-2">Raw Logit</th>
                    <th className="px-2.5 py-2">Softmax Prob</th>
                    <th className="px-2.5 py-2">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {result.candidates.map((c) => (
                    <tr key={c.token_id} className="hover:bg-slate-800/40">
                      <td className="px-2.5 py-2 font-mono text-slate-400">#{c.rank}</td>
                      <td className="px-2.5 py-2 font-mono font-semibold text-cyan-300">{c.token}</td>
                      <td className="px-2.5 py-2 font-mono text-slate-300">{c.raw_logit.toFixed(3)}</td>
                      <td className="px-2.5 py-2 font-mono text-violet-300">
                        {(c.probability * 100).toFixed(2)}%
                      </td>
                      <td className="px-2.5 py-2">
                        <button
                          type="button"
                          onClick={() => void appendTokenAndPredict(c.token)}
                          className="inline-flex items-center gap-1 rounded border border-slate-700 px-2 py-0.5 text-[11px] text-slate-200 hover:border-cyan-500/50"
                        >
                          Append <ArrowRight className="h-3 w-3" />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
