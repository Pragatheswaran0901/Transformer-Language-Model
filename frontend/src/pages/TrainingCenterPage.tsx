import React, { useEffect, useRef, useState } from "react";
import { Activity, Play, Square } from "lucide-react";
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
import { apiClient, createTrainingWebSocket } from "../api/client";
import { MetricCard } from "../components/MetricCard";
import { StatusBadge } from "../components/StatusBadge";
import type { CorpusInfo, EpochRecord, ExperimentSummary, TrainingStatus } from "../types/api";

interface TrainingCenterPageProps {
  onTrainingFinished: (experimentId: string) => void;
}

export const TrainingCenterPage: React.FC<TrainingCenterPageProps> = ({ onTrainingFinished }) => {
  const [corpora, setCorpora] = useState<CorpusInfo[]>([]);
  const [corpusId, setCorpusId] = useState("shakespeare");
  const [epochs, setEpochs] = useState(15);
  const [batchSize, setBatchSize] = useState(32);
  const [learningRate, setLearningRate] = useState(0.001);
  const [weightDecay, setWeightDecay] = useState(0.01);
  const [seqLen, setSeqLen] = useState(24);
  const [gradClip, setGradClip] = useState(1.0);
  const [patience, setPatience] = useState(5);

  const [status, setStatus] = useState<TrainingStatus | null>(null);
  const [history, setHistory] = useState<EpochRecord[]>([]);
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [error, setError] = useState<string | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  const refreshMetadata = async () => {
    try {
      const [corpRes, statusRes, expRes] = await Promise.all([
        apiClient.getCorpora(),
        apiClient.getTrainingStatus(),
        apiClient.getExperiments(),
      ]);
      setCorpora(corpRes.corpora);
      setStatus(statusRes);
      setExperiments(expRes.experiments);
      if (statusRes.experiment_id) {
        const histRes = await apiClient.getTrainingHistory(statusRes.experiment_id);
        setHistory(histRes.history);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load training state");
    }
  };

  useEffect(() => {
    void refreshMetadata();
    return () => {
      wsRef.current?.close();
    };
  }, []);

  const connectTelemetry = (experimentId: string) => {
    wsRef.current?.close();
    const ws = createTrainingWebSocket(experimentId);
    wsRef.current = ws;

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === "snapshot") {
          if (msg.status) setStatus(msg.status);
          if (Array.isArray(msg.history)) setHistory(msg.history);
        } else if (msg.type === "batch_progress") {
          setStatus((prev) =>
            prev
              ? {
                  ...prev,
                  status: "running",
                  current_epoch: msg.epoch,
                  batch_progress: msg.batch_progress,
                }
              : prev
          );
        } else if (msg.type === "epoch_completed") {
          if (msg.status) setStatus(msg.status);
          if (msg.record) {
            setHistory((prev) => {
              const filtered = prev.filter((r) => r.epoch !== msg.record.epoch);
              return [...filtered, msg.record].sort((a, b) => a.epoch - b.epoch);
            });
          }
        } else if (msg.type === "training_finished" || msg.type === "training_failed") {
          if (msg.status) setStatus(msg.status);
          if (Array.isArray(msg.history)) setHistory(msg.history);
          void apiClient.getExperiments().then((res) => setExperiments(res.experiments));
          if (msg.type === "training_finished" && msg.experiment_id) {
            onTrainingFinished(msg.experiment_id);
          }
        }
      } catch {
        // Ignore malformed telemetry packets
      }
    };
  };

  const handleStart = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setHistory([]);
    try {
      const res = await apiClient.startTraining({
        corpus_id: corpusId,
        epochs,
        batch_size: batchSize,
        learning_rate: learningRate,
        weight_decay: weightDecay,
        seq_len: seqLen,
        stride: 1,
        grad_clip: gradClip,
        early_stopping_patience: patience,
        lowercase: true,
      });
      setStatus(res.status);
      connectTelemetry(res.experiment_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start training");
    }
  };

  const handleStop = async () => {
    try {
      const res = await apiClient.stopTraining();
      setStatus(res.status);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to stop training");
    }
  };

  const isRunning = status?.status === "running" || status?.status === "starting" || status?.status === "stopping";
  const epochPct =
    status && status.total_epochs > 0
      ? Math.round(((Math.max(0, status.current_epoch - 1) + status.batch_progress) / status.total_epochs) * 100)
      : 0;

  return (
    <div className="space-y-6">
      {error && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* Hyperparameter Form */}
      <form onSubmit={handleStart} className="glass-card rounded-xl p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">PyTorch AdamW Training Configuration</h3>
            <p className="text-xs text-slate-400">
              Asynchronous background training with Cross-Entropy Loss, gradient clipping, and early stopping.
            </p>
          </div>
          {status && <StatusBadge status={status.status} label={`State: ${status.status}`} />}
        </div>

        <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
          <div className="col-span-2 sm:col-span-1">
            <label className="mb-1 block text-xs text-slate-400">Corpus</label>
            <select
              value={corpusId}
              onChange={(e) => setCorpusId(e.target.value)}
              disabled={isRunning}
              className="w-full rounded-lg border border-slate-700 bg-navyPanel px-2.5 py-2 text-xs text-slate-100"
            >
              {corpora.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs text-slate-400">Epochs</label>
            <input
              type="number"
              min={1}
              max={100}
              value={epochs}
              onChange={(e) => setEpochs(Number(e.target.value))}
              disabled={isRunning}
              className="w-full rounded-lg border border-slate-700 bg-navyPanel px-2.5 py-2 text-xs text-slate-100"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs text-slate-400">Batch Size</label>
            <input
              type="number"
              min={4}
              max={128}
              value={batchSize}
              onChange={(e) => setBatchSize(Number(e.target.value))}
              disabled={isRunning}
              className="w-full rounded-lg border border-slate-700 bg-navyPanel px-2.5 py-2 text-xs text-slate-100"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs text-slate-400">Learning Rate</label>
            <input
              type="number"
              step={0.0001}
              min={0.0001}
              max={0.05}
              value={learningRate}
              onChange={(e) => setLearningRate(Number(e.target.value))}
              disabled={isRunning}
              className="w-full rounded-lg border border-slate-700 bg-navyPanel px-2.5 py-2 text-xs text-slate-100"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs text-slate-400">Weight Decay</label>
            <input
              type="number"
              step={0.005}
              min={0}
              max={0.5}
              value={weightDecay}
              onChange={(e) => setWeightDecay(Number(e.target.value))}
              disabled={isRunning}
              className="w-full rounded-lg border border-slate-700 bg-navyPanel px-2.5 py-2 text-xs text-slate-100"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs text-slate-400">Sequence Length</label>
            <input
              type="number"
              min={4}
              max={32}
              value={seqLen}
              onChange={(e) => setSeqLen(Number(e.target.value))}
              disabled={isRunning}
              className="w-full rounded-lg border border-slate-700 bg-navyPanel px-2.5 py-2 text-xs text-slate-100"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs text-slate-400">Gradient Clipping</label>
            <input
              type="number"
              step={0.1}
              min={0}
              max={5}
              value={gradClip}
              onChange={(e) => setGradClip(Number(e.target.value))}
              disabled={isRunning}
              className="w-full rounded-lg border border-slate-700 bg-navyPanel px-2.5 py-2 text-xs text-slate-100"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs text-slate-400">Early Stop Patience</label>
            <input
              type="number"
              min={0}
              max={20}
              value={patience}
              onChange={(e) => setPatience(Number(e.target.value))}
              disabled={isRunning}
              className="w-full rounded-lg border border-slate-700 bg-navyPanel px-2.5 py-2 text-xs text-slate-100"
            />
          </div>
        </div>

        <div className="mt-5 flex flex-wrap items-center gap-3">
          <button
            type="submit"
            disabled={isRunning}
            className="inline-flex items-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            Start Training
          </button>
          <button
            type="button"
            disabled={!isRunning}
            onClick={() => void handleStop()}
            className="inline-flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2 text-xs font-semibold text-rose-300 hover:bg-rose-500/20 disabled:opacity-40"
          >
            <Square className="h-3.5 w-3.5" />
            Stop Training
          </button>

          {status?.experiment_id && (
            <span className="font-mono text-xs text-slate-400">
              Run: <strong className="text-slate-200">{status.experiment_id}</strong>
            </span>
          )}
        </div>

        {status && status.total_epochs > 0 && (
          <div className="mt-4">
            <div className="mb-1 flex justify-between text-xs text-slate-400">
              <span>
                Epoch {status.current_epoch} / {status.total_epochs}
              </span>
              <span className="font-mono">{epochPct}%</span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-violet-500 transition-all"
                style={{ width: `${Math.min(100, epochPct)}%` }}
              />
            </div>
          </div>
        )}
      </form>

      {/* Live Metrics */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
        <MetricCard
          label="Train Loss"
          value={status?.train_loss !== null && status?.train_loss !== undefined ? status.train_loss.toFixed(4) : "—"}
          icon={Activity}
          accent="cyan"
        />
        <MetricCard
          label="Val Loss"
          value={status?.val_loss !== null && status?.val_loss !== undefined ? status.val_loss.toFixed(4) : "—"}
          sublabel={status?.best_epoch ? `Best Epoch: ${status.best_epoch}` : undefined}
          icon={Activity}
          accent="violet"
        />
        <MetricCard
          label="Perplexity"
          value={status?.perplexity !== null && status?.perplexity !== undefined ? status.perplexity.toFixed(2) : "—"}
          icon={Activity}
          accent="emerald"
        />
        <MetricCard
          label="Learning Rate"
          value={status?.learning_rate ?? "—"}
          icon={Activity}
          accent="amber"
        />
        <MetricCard
          label="Epoch Duration"
          value={status?.epoch_duration !== null && status?.epoch_duration !== undefined ? `${status.epoch_duration.toFixed(2)}s` : "—"}
          icon={Activity}
          accent="slate"
        />
      </div>

      {/* Live Loss Chart */}
      <div className="glass-card rounded-xl p-5">
        <h4 className="mb-1 text-sm font-semibold text-slate-100">Live Training Telemetry</h4>
        <p className="mb-4 text-xs text-slate-400">
          Streamed via WebSocket from PyTorch training loop
        </p>
        {history.length === 0 ? (
          <div className="flex h-60 items-center justify-center rounded-lg border border-dashed border-slate-800 text-xs text-slate-500">
            Start a training job to stream epoch-by-epoch loss and validation curves.
          </div>
        ) : (
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: "12px" }} />
                <Legend />
                <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#22d3ee" strokeWidth={2} />
                <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#8b5cf6" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      {/* Persisted Experiments */}
      <div className="glass-card rounded-xl p-5">
        <h4 className="mb-3 text-sm font-semibold text-slate-100">Persisted Experiment Checkpoints</h4>
        {experiments.length === 0 ? (
          <p className="text-xs text-slate-500">No experiments persisted yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Experiment ID</th>
                  <th className="py-2 pr-4">Corpus</th>
                  <th className="py-2 pr-4">Status</th>
                  <th className="py-2 pr-4">Best Epoch</th>
                  <th className="py-2 pr-4">Best Val Loss</th>
                  <th className="py-2 pr-4">Test PPL</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {experiments.map((exp) => (
                  <tr key={exp.experiment_id}>
                    <td className="py-2 pr-4 font-mono text-cyan-300">{exp.experiment_id}</td>
                    <td className="py-2 pr-4 text-slate-300">{exp.corpus_id}</td>
                    <td className="py-2 pr-4">
                      <StatusBadge status={exp.status} />
                    </td>
                    <td className="py-2 pr-4 font-mono">{exp.best_epoch ?? "—"}</td>
                    <td className="py-2 pr-4 font-mono">
                      {exp.best_val_loss !== null ? exp.best_val_loss.toFixed(4) : "—"}
                    </td>
                    <td className="py-2 pr-4 font-mono">
                      {exp.latest_perplexity !== null ? exp.latest_perplexity.toFixed(2) : "—"}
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
