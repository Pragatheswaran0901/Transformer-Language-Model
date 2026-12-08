import React, { useEffect, useState } from "react";
import {
  Activity,
  Cpu,
  Database,
  Gauge,
  Layers,
  Play,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiClient } from "../api/client";
import { MetricCard } from "../components/MetricCard";
import { StatusBadge } from "../components/StatusBadge";
import type { DashboardOverview, NavModuleId } from "../types/api";

interface DashboardPageProps {
  selectedExperimentId: string | null;
  onSelectExperiment: (id: string | null) => void;
  onNavigate: (module: NavModuleId) => void;
}

export const DashboardPage: React.FC<DashboardPageProps> = ({
  selectedExperimentId,
  onSelectExperiment,
  onNavigate,
}) => {
  const [overview, setOverview] = useState<DashboardOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadOverview = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await apiClient.getDashboardOverview("shakespeare", selectedExperimentId);
      setOverview(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load dashboard overview");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadOverview();
  }, [selectedExperimentId]);

  if (loading) {
    return (
      <div className="glass-card rounded-xl p-8 text-center text-sm text-slate-400">
        Loading real-time PyTorch studio overview...
      </div>
    );
  }

  if (error || !overview) {
    return (
      <div className="glass-card rounded-xl border-rose-500/30 p-6 text-sm text-rose-300">
        <p className="font-medium">Unable to load dashboard overview</p>
        <p className="mt-1 text-xs text-rose-400">{error}</p>
        <button
          type="button"
          onClick={() => void loadOverview()}
          className="mt-4 rounded-lg border border-slate-700 bg-navyPanel px-3 py-1.5 text-xs text-slate-200 hover:border-cyan-500/40"
        >
          Retry
        </button>
      </div>
    );
  }

  const fmtLoss = (val: number | null) => (val !== null ? val.toFixed(4) : "—");
  const fmtPct = (val: number | null) => (val !== null ? `${(val * 100).toFixed(2)}%` : "—");
  const fmtPpl = (val: number | null) => (val !== null ? val.toFixed(2) : "—");

  return (
    <div className="space-y-6">
      {/* Status Banner */}
      <div className="glass-card flex flex-wrap items-center justify-between gap-4 rounded-xl p-5">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h3 className="text-lg font-semibold text-slate-100">
              Transformer Language Modeling Overview
            </h3>
            <StatusBadge status={overview.model_status} label={`Model: ${overview.model_status}`} />
            <StatusBadge status={overview.backend_status} label={`Backend: ${overview.backend_status}`} />
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Active Corpus: <span className="font-mono text-cyan-300">{overview.corpus_id}</span>
            {overview.active_experiment_id && (
              <>
                {" · "}Checkpoint:{" "}
                <span className="font-mono text-violet-300">{overview.active_experiment_id}</span>
              </>
            )}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => void loadOverview()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-navyPanel px-3 py-2 text-xs font-medium text-slate-200 hover:border-cyan-500/40"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
          <button
            type="button"
            onClick={() => onNavigate("training")}
            className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-500 px-3.5 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
          >
            <Play className="h-3.5 w-3.5" />
            Train Model
          </button>
        </div>
      </div>

      {/* Key Metrics Grid */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
        <MetricCard
          label="Vocabulary Size"
          value={overview.vocab_size.toLocaleString()}
          sublabel="Regex tokens + special IDs"
          icon={Database}
          accent="cyan"
        />
        <MetricCard
          label="Training Samples"
          value={overview.training_samples.toLocaleString()}
          sublabel={`Val: ${overview.validation_samples.toLocaleString()} · Test: ${overview.test_samples.toLocaleString()}`}
          icon={Layers}
          accent="violet"
        />
        <MetricCard
          label="Total Parameters"
          value={overview.total_parameters.toLocaleString()}
          sublabel="128d · 4 heads · 2 blocks"
          icon={Cpu}
          accent="cyan"
        />
        <MetricCard
          label="Training Epochs"
          value={overview.epochs_completed}
          sublabel={`Train Loss: ${fmtLoss(overview.current_training_loss)}`}
          icon={Activity}
          accent="emerald"
        />
        <MetricCard
          label="Validation Loss"
          value={fmtLoss(overview.validation_loss)}
          sublabel={`Perplexity: ${fmtPpl(overview.perplexity)}`}
          icon={Gauge}
          accent="amber"
        />
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <MetricCard
          label="Perplexity"
          value={fmtPpl(overview.perplexity)}
          sublabel="exp(Cross-Entropy Loss)"
          icon={Sparkles}
          accent="violet"
        />
        <MetricCard
          label="Top-1 Accuracy"
          value={fmtPct(overview.top1_accuracy)}
          sublabel="Exact next-token match"
          icon={Activity}
          accent="emerald"
        />
        <MetricCard
          label="Top-5 Accuracy"
          value={fmtPct(overview.top5_accuracy)}
          sublabel="Ground truth in top-5 logits"
          icon={Activity}
          accent="cyan"
        />
      </div>

      {/* Charts & Experiment History */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="glass-card rounded-xl p-5 lg:col-span-7">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h4 className="text-sm font-semibold text-slate-100">Training & Validation Loss</h4>
              <p className="text-xs text-slate-400">Actual Cross-Entropy loss across completed epochs</p>
            </div>
          </div>
          {overview.recent_history.length === 0 ? (
            <div className="flex h-64 flex-col items-center justify-center rounded-lg border border-dashed border-slate-800 text-center">
              <p className="text-sm text-slate-400">No training history recorded yet.</p>
              <button
                type="button"
                onClick={() => onNavigate("training")}
                className="mt-3 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-300 hover:bg-cyan-500/20"
              >
                Launch First Training Run
              </button>
            </div>
          ) : (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={overview.recent_history}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={12} />
                  <YAxis stroke="#94a3b8" fontSize={12} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      borderColor: "#334155",
                      borderRadius: "8px",
                      fontSize: "12px",
                    }}
                  />
                  <Legend />
                  <Line
                    type="monotone"
                    dataKey="train_loss"
                    name="Train Loss"
                    stroke="#22d3ee"
                    strokeWidth={2}
                    dot={{ r: 3 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="val_loss"
                    name="Val Loss"
                    stroke="#8b5cf6"
                    strokeWidth={2}
                    dot={{ r: 3 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="glass-card rounded-xl p-5 lg:col-span-5">
          <h4 className="mb-1 text-sm font-semibold text-slate-100">Recent Experiment History</h4>
          <p className="mb-4 text-xs text-slate-400">Select a persisted checkpoint to inspect or run inference</p>

          {overview.recent_experiments.length === 0 ? (
            <div className="flex h-64 items-center justify-center rounded-lg border border-dashed border-slate-800 text-xs text-slate-500">
              Completed experiments will appear here with persisted vocabularies and weights.
            </div>
          ) : (
            <div className="max-h-64 space-y-2 overflow-y-auto pr-1">
              {overview.recent_experiments.map((exp) => {
                const isSelected = exp.experiment_id === overview.active_experiment_id;
                return (
                  <button
                    key={exp.experiment_id}
                    type="button"
                    onClick={() => onSelectExperiment(exp.experiment_id)}
                    className={`w-full rounded-lg border p-3 text-left transition-colors ${
                      isSelected
                        ? "border-cyan-500/40 bg-cyan-500/10"
                        : "border-slate-800 bg-navyPanel/60 hover:border-slate-700"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-xs font-medium text-slate-200">
                        {exp.experiment_id}
                      </span>
                      <StatusBadge status={exp.status} />
                    </div>
                    <div className="mt-1.5 flex flex-wrap items-center gap-3 text-[11px] text-slate-400">
                      <span>Corpus: {exp.corpus_id}</span>
                      <span>Epochs: {exp.epochs_completed}</span>
                      <span>
                        Val Loss: {exp.latest_val_loss !== null ? exp.latest_val_loss.toFixed(3) : "—"}
                      </span>
                      <span>
                        PPL: {exp.latest_perplexity !== null ? exp.latest_perplexity.toFixed(2) : "—"}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
