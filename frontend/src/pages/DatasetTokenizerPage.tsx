import React, { useEffect, useState } from "react";
import { Database, FileText, Search, Upload } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiClient } from "../api/client";
import { MetricCard } from "../components/MetricCard";
import type { CorpusInfo, DatasetStatistics, TokenizerEncodeResponse } from "../types/api";

export const DatasetTokenizerPage: React.FC = () => {
  const [corpora, setCorpora] = useState<CorpusInfo[]>([]);
  const [corpusId, setCorpusId] = useState("shakespeare");
  const [seqLen, setSeqLen] = useState(16);
  const [stride, setStride] = useState(1);
  const [lowercase, setLowercase] = useState(true);

  const [stats, setStats] = useState<DatasetStatistics | null>(null);
  const [vocabEntries, setVocabEntries] = useState<
    Array<{ id: number; token: string; frequency: number; is_special: boolean }>
  >([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Custom upload state
  const [customName, setCustomName] = useState("my_custom_corpus");
  const [customText, setCustomText] = useState("");
  const [uploading, setUploading] = useState(false);

  // Tokenizer inspector state
  const [inspectInput, setInspectInput] = useState(
    "Speak softly, friends, for stars keep watch above the sleeping town!"
  );
  const [inspectResult, setInspectResult] = useState<TokenizerEncodeResponse | null>(null);

  const loadCorporaAndStats = async (targetCorpus = corpusId) => {
    setLoading(true);
    setError(null);
    try {
      const [corpRes, statsRes, vocabRes] = await Promise.all([
        apiClient.getCorpora(),
        apiClient.getDatasetStatistics(targetCorpus, seqLen, stride, lowercase),
        apiClient.getVocabulary(targetCorpus, null, lowercase),
      ]);
      setCorpora(corpRes.corpora);
      setStats(statsRes);
      setVocabEntries(vocabRes.entries);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load dataset statistics");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadCorporaAndStats(corpusId);
  }, [corpusId, seqLen, stride, lowercase]);

  const handleInspect = async () => {
    try {
      const res = await apiClient.encodeText({
        text: inspectInput,
        corpus_id: corpusId,
        lowercase,
      });
      setInspectResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to tokenize text");
    }
  };

  useEffect(() => {
    void handleInspect();
  }, [corpusId, lowercase]);

  const handleCustomTextUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!customText.trim()) return;
    setUploading(true);
    setError(null);
    try {
      const res = await apiClient.uploadCorpusJson(customName, customText);
      setCorpusId(res.corpus_id);
      setCustomText("");
      await loadCorporaAndStats(res.corpus_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setError(null);
    try {
      const res = await apiClient.uploadCorpusFile(file);
      setCorpusId(res.corpus_id);
      await loadCorporaAndStats(res.corpus_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "File upload failed");
    } finally {
      setUploading(false);
    }
  };

  const splitChartData = stats
    ? [
        {
          split: "Train (70%)",
          tokens: stats.splits.train.tokens,
          samples: stats.splits.train.samples,
        },
        {
          split: "Validation (15%)",
          tokens: stats.splits.validation.tokens,
          samples: stats.splits.validation.samples,
        },
        {
          split: "Test (15%)",
          tokens: stats.splits.test.tokens,
          samples: stats.splits.test.samples,
        },
      ]
    : [];

  const topFreqData = stats?.tokenizer_stats.top_tokens.slice(0, 15) ?? [];

  return (
    <div className="space-y-6">
      {error && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* Configuration & Corpus Selector */}
      <div className="glass-card rounded-xl p-5">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
          <div className="md:col-span-2">
            <label className="mb-1.5 block text-xs font-medium text-slate-300">Select Corpus</label>
            <select
              value={corpusId}
              onChange={(e) => setCorpusId(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-navyPanel px-3 py-2 text-sm text-slate-100 focus:border-cyan-500/50 focus:outline-none"
            >
              {corpora.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name} ({c.word_count} words)
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Sequence Length ({seqLen})
            </label>
            <input
              type="range"
              min={4}
              max={32}
              value={seqLen}
              onChange={(e) => setSeqLen(Number(e.target.value))}
              className="w-full accent-cyan-400"
            />
          </div>

          <div className="flex items-end justify-between gap-3">
            <div className="flex-1">
              <label className="mb-1.5 block text-xs font-medium text-slate-300">Stride</label>
              <input
                type="number"
                min={1}
                max={16}
                value={stride}
                onChange={(e) => setStride(Math.max(1, Number(e.target.value)))}
                className="w-full rounded-lg border border-slate-700 bg-navyPanel px-3 py-1.5 text-sm text-slate-100"
              />
            </div>
            <label className="flex cursor-pointer items-center gap-2 pb-2 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={lowercase}
                onChange={(e) => setLowercase(e.target.checked)}
                className="rounded border-slate-600 accent-cyan-400"
              />
              Lowercase
            </label>
          </div>
        </div>
      </div>

      {/* Stats Grid */}
      {stats && (
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
          <MetricCard label="Word Count" value={stats.word_count.toLocaleString()} icon={FileText} accent="cyan" />
          <MetricCard label="Character Count" value={stats.char_count.toLocaleString()} icon={Database} accent="violet" />
          <MetricCard label="Total Tokens" value={stats.token_count.toLocaleString()} icon={Database} accent="emerald" />
          <MetricCard
            label="Train Vocabulary"
            value={stats.vocab_size.toLocaleString()}
            sublabel="Built strictly from train split"
            icon={Search}
            accent="amber"
          />
        </div>
      )}

      {/* Interactive Tokenizer Inspector */}
      <div className="glass-card rounded-xl p-5">
        <h3 className="text-sm font-semibold text-slate-100">Interactive Tokenizer Inspector</h3>
        <p className="mt-0.5 text-xs text-slate-400">
          Enter text to inspect regex tokenization, normalization, numeric IDs, and out-of-vocabulary (&lt;unk&gt;) handling.
        </p>

        <div className="mt-4 flex flex-col gap-3 sm:flex-row">
          <input
            type="text"
            value={inspectInput}
            onChange={(e) => setInspectInput(e.target.value)}
            placeholder="Enter text to tokenize..."
            className="flex-1 rounded-lg border border-slate-700 bg-navyPanel px-3 py-2 text-sm text-slate-100 focus:border-cyan-500/50 focus:outline-none"
          />
          <button
            type="button"
            onClick={() => void handleInspect()}
            className="rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
          >
            Tokenize & Inspect
          </button>
        </div>

        {inspectResult && (
          <div className="mt-4 space-y-3">
            <div className="flex flex-wrap gap-4 text-xs text-slate-300">
              <span>
                Tokens: <strong className="font-mono text-cyan-300">{inspectResult.token_count}</strong>
              </span>
              <span>
                Unknown (&lt;unk&gt;):{" "}
                <strong className="font-mono text-amber-300">{inspectResult.unknown_count}</strong>
              </span>
              <span>
                Vocab Size: <strong className="font-mono text-violet-300">{inspectResult.vocab_size}</strong>
              </span>
            </div>

            <div className="flex flex-wrap gap-2">
              {inspectResult.items.map((item) => (
                <div
                  key={`${item.position}-${item.token}`}
                  className={`rounded-lg border px-2.5 py-1.5 text-xs ${
                    item.is_unknown
                      ? "border-amber-500/40 bg-amber-500/10 text-amber-200"
                      : "border-slate-700 bg-navyPanel text-slate-200"
                  }`}
                >
                  <span className="font-mono font-semibold">{item.token}</span>
                  <span className="ml-1.5 font-mono text-[10px] text-cyan-400">#{item.token_id}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Charts: Split & Token Frequencies */}
      {stats && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="glass-card rounded-xl p-5">
            <h4 className="mb-1 text-sm font-semibold text-slate-100">
              Deterministic Train / Validation / Test Splits
            </h4>
            <p className="mb-4 text-xs text-slate-400">
              Val &lt;unk&gt;: {stats.splits.validation.unknown_tokens} · Test &lt;unk&gt;:{" "}
              {stats.splits.test.unknown_tokens} (zero data leakage)
            </p>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={splitChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="split" stroke="#94a3b8" fontSize={12} />
                  <YAxis stroke="#94a3b8" fontSize={12} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: "12px" }}
                  />
                  <Bar dataKey="tokens" name="Tokens" fill="#22d3ee" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="samples" name="Sliding Windows" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="glass-card rounded-xl p-5">
            <h4 className="mb-1 text-sm font-semibold text-slate-100">Top Token Frequencies</h4>
            <p className="mb-4 text-xs text-slate-400">Most frequent tokens in the training split</p>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={topFreqData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="token" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={12} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: "12px" }}
                  />
                  <Bar dataKey="frequency" name="Frequency" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* Sliding-Window Previews */}
      {stats && (
        <div className="glass-card rounded-xl p-5">
          <h4 className="mb-1 text-sm font-semibold text-slate-100">
            Sliding-Window Next-Token Sequences (Shifted by +1)
          </h4>
          <p className="mb-4 text-xs text-slate-400">
            Each input window predicts the sequence shifted right by exactly one token.
          </p>
          <div className="space-y-3">
            {stats.sliding_window_previews.slice(0, 4).map((win) => (
              <div key={win.index} className="rounded-lg border border-slate-800 bg-navyPanel/70 p-3 text-xs">
                <div className="mb-1 font-mono text-[11px] text-slate-400">Window #{win.index}</div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="font-semibold text-cyan-300">Input:</span>
                  {win.input_tokens.map((t, i) => (
                    <span key={i} className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-slate-200">
                      {t}
                    </span>
                  ))}
                </div>
                <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                  <span className="font-semibold text-violet-300">Target:</span>
                  {win.target_tokens.map((t, i) => (
                    <span key={i} className="rounded bg-violet-950/60 px-1.5 py-0.5 font-mono text-violet-200">
                      {t}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Custom Corpus Upload + Vocabulary Table */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="glass-card rounded-xl p-5">
          <h4 className="mb-1 flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Upload className="h-4 w-4 text-cyan-400" />
            Upload or Paste Custom Corpus
          </h4>
          <p className="mb-4 text-xs text-slate-400">
            Upload a `.txt` / `.md` document or paste custom training text directly.
          </p>
          <div className="mb-4">
            <input
              type="file"
              accept=".txt,.md,.csv"
              onChange={handleFileUpload}
              className="block w-full text-xs text-slate-300 file:mr-3 file:rounded-lg file:border file:border-slate-700 file:bg-navyPanel file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-cyan-300 hover:file:border-cyan-500/40"
            />
          </div>
          <form onSubmit={handleCustomTextUpload} className="space-y-3">
            <input
              type="text"
              value={customName}
              onChange={(e) => setCustomName(e.target.value)}
              placeholder="Corpus name"
              className="w-full rounded-lg border border-slate-700 bg-navyPanel px-3 py-2 text-xs text-slate-100"
            />
            <textarea
              rows={5}
              value={customText}
              onChange={(e) => setCustomText(e.target.value)}
              placeholder="Paste at least several sentences of training text..."
              className="w-full rounded-lg border border-slate-700 bg-navyPanel p-3 text-xs text-slate-100"
            />
            <button
              type="submit"
              disabled={uploading || customText.trim().length < 10}
              className="rounded-lg bg-violet-600 px-4 py-2 text-xs font-semibold text-white hover:bg-violet-500 disabled:opacity-50"
            >
              {uploading ? "Uploading..." : "Save Custom Corpus"}
            </button>
          </form>
        </div>

        <div className="glass-card rounded-xl p-5">
          <h4 className="mb-1 text-sm font-semibold text-slate-100">Vocabulary Table</h4>
          <p className="mb-3 text-xs text-slate-400">
            First {vocabEntries.length} token-to-ID mappings (including special tokens)
          </p>
          <div className="max-h-72 overflow-y-auto rounded-lg border border-slate-800">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-navyPanel text-slate-400">
                <tr>
                  <th className="px-3 py-2">ID</th>
                  <th className="px-3 py-2">Token</th>
                  <th className="px-3 py-2">Train Freq</th>
                  <th className="px-3 py-2">Type</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {vocabEntries.map((entry) => (
                  <tr key={entry.id} className="hover:bg-slate-800/30">
                    <td className="px-3 py-1.5 font-mono text-cyan-300">{entry.id}</td>
                    <td className="px-3 py-1.5 font-mono text-slate-200">{entry.token}</td>
                    <td className="px-3 py-1.5 font-mono text-slate-400">{entry.frequency}</td>
                    <td className="px-3 py-1.5 text-slate-400">
                      {entry.is_special ? "Special" : "Lexical"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {loading && <p className="mt-2 text-xs text-slate-500">Updating...</p>}
        </div>
      </div>
    </div>
  );
};
