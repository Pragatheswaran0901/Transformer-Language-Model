import React, { useEffect, useState } from "react";
import { FlaskConical, RefreshCw } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiClient } from "../api/client";
import { MetricCard } from "../components/MetricCard";
import type { EvaluationResponse } from "../types/api";

interface ModelEvaluationPageProps {
  selectedExperimentId: string | null;
}

export const ModelEvaluationPage: React.FC<ModelEvaluationPageProps> = ({ selectedExperimentId }) => {
  const [evalData, setEvalData] = useState<EvaluationResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runEvaluation = async (force = false) => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiClient.evaluateModel(selectedExperimentId, force);
      setEvalData(res);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "No trained checkpoint found. Train a model first."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void runEvaluation(false);
  }, [selectedExperimentId]);

  if (loading && !evalData) {
    return (
      <div className="glass-card rounded-xl p-8 text-center text-sm text-slate-400">
        Evaluating checkpoint on held-out test set...
      </div>
    );
  }

  if (error) {
    return (
      <div className="glass-card rounded-xl border-amber-500/30 p-6 text-sm text-amber-300">
        <p className="font-medium">Evaluation Unavailable</p>
        <p className="mt-1 text-xs">{error}</p>
      </div>
    );
  }

  if (!evalData) return null;

  const topkChartData = [
    { metric: "Top-1", accuracy: Number((evalData.top1_accuracy * 100).toFixed(2)) },
    { metric: "Top-3", accuracy: Number((evalData.top3_accuracy * 100).toFixed(2)) },
    { metric: "Top-5", accuracy: Number((evalData.top5_accuracy * 100).toFixed(2)) },
  ];

  return (
    <div className="space-y-6">
      <div className="glass-card flex flex-wrap items-center justify-between gap-4 rounded-xl p-5">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">Held-Out Test Set Evaluation</h3>
          <p className="text-xs text-slate-400">
            Experiment <span className="font-mono text-cyan-300">{evalData.experiment_id}</span> ·{" "}
            {evalData.evaluated_tokens.toLocaleString()} tokens across {evalData.evaluated_samples} windows
          </p>
        </div>
        <button
          type="button"
          onClick={() => void runEvaluation(true)}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-navyPanel px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-cyan-500/40"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Recompute Evaluation
        </button>
      </div>

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
        <MetricCard
          label="Cross-Entropy Loss"
          value={evalData.cross_entropy_loss.toFixed(4)}
          icon={FlaskConical}
          accent="cyan"
        />
        <MetricCard
          label="Perplexity"
          value={evalData.perplexity.toFixed(2)}
          icon={FlaskConical}
          accent="violet"
        />
        <MetricCard
          label="Top-1 Accuracy"
          value={`${(evalData.top1_accuracy * 100).toFixed(2)}%`}
          icon={FlaskConical}
          accent="emerald"
        />
        <MetricCard
          label="Top-3 Accuracy"
          value={`${(evalData.top3_accuracy * 100).toFixed(2)}%`}
          icon={FlaskConical}
          accent="amber"
        />
        <MetricCard
          label="Top-5 Accuracy"
          value={`${(evalData.top5_accuracy * 100).toFixed(2)}%`}
          icon={FlaskConical}
          accent="cyan"
        />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="glass-card rounded-xl p-5 lg:col-span-5">
          <h4 className="mb-1 text-sm font-semibold text-slate-100">Top-K Accuracy Comparison</h4>
          <p className="mb-4 text-xs text-slate-400">Percentage of test tokens matching top-k logits</p>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={topkChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="metric" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} domain={[0, 100]} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: "12px" }} />
                <Bar dataKey="accuracy" name="Accuracy (%)" fill="#22d3ee" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="glass-card rounded-xl p-5 lg:col-span-7">
          <h4 className="mb-1 text-sm font-semibold text-slate-100">
            Expected vs Predicted Token Examples
          </h4>
          <p className="mb-3 text-xs text-slate-400">Actual next-token predictions on held-out sequences</p>
          <div className="max-h-64 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-navyPanel text-slate-400">
                <tr>
                  <th className="px-2.5 py-2">Context Tail</th>
                  <th className="px-2.5 py-2">Expected</th>
                  <th className="px-2.5 py-2">Predicted</th>
                  <th className="px-2.5 py-2">Prob</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {evalData.prediction_examples.map((ex, idx) => (
                  <tr key={idx}>
                    <td className="max-w-[220px] truncate px-2.5 py-2 font-mono text-slate-300">
                      {ex.context_text}
                    </td>
                    <td className="px-2.5 py-2 font-mono text-emerald-300">{ex.expected_token}</td>
                    <td
                      className={`px-2.5 py-2 font-mono ${
                        ex.is_correct ? "text-emerald-300" : "text-rose-300"
                      }`}
                    >
                      {ex.predicted_token}
                    </td>
                    <td className="px-2.5 py-2 font-mono text-slate-400">
                      {(ex.predicted_probability * 100).toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Incorrect Predictions */}
      <div className="glass-card rounded-xl p-5">
        <h4 className="mb-1 text-sm font-semibold text-slate-100">Incorrect Predictions Analysis</h4>
        <p className="mb-3 text-xs text-slate-400">
          Cases where argmax predicted token differed from ground-truth next token
        </p>
        {evalData.incorrect_predictions.length === 0 ? (
          <p className="text-xs text-emerald-300">No mispredictions observed in sampled sequences.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Context</th>
                  <th className="py-2 pr-4">Expected Token</th>
                  <th className="py-2 pr-4">Expected Prob</th>
                  <th className="py-2 pr-4">Predicted Token</th>
                  <th className="py-2 pr-4">Predicted Prob</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {evalData.incorrect_predictions.slice(0, 12).map((ex, idx) => (
                  <tr key={idx}>
                    <td className="max-w-[280px] truncate py-2 pr-4 font-mono text-slate-300">
                      {ex.context_text}
                    </td>
                    <td className="py-2 pr-4 font-mono text-emerald-300">{ex.expected_token}</td>
                    <td className="py-2 pr-4 font-mono text-slate-400">
                      {(ex.expected_probability * 100).toFixed(2)}%
                    </td>
                    <td className="py-2 pr-4 font-mono text-rose-300">{ex.predicted_token}</td>
                    <td className="py-2 pr-4 font-mono text-slate-400">
                      {(ex.predicted_probability * 100).toFixed(2)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
