import type {
  AttentionVisualizeResponse,
  CorpusInfo,
  DashboardOverview,
  DatasetStatistics,
  EpochRecord,
  EvaluationResponse,
  ExperimentSummary,
  GenerateResponse,
  HealthResponse,
  ModelArchitectureResponse,
  NextTokenResponse,
  TokenizerEncodeResponse,
  TrainingStatus,
} from "../types/api";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const errBody = await response.json();
      if (errBody?.detail) {
        message = typeof errBody.detail === "string" ? errBody.detail : JSON.stringify(errBody.detail);
      }
    } catch {
      // Ignore parse failures
    }
    throw new Error(message);
  }
  return (await response.json()) as T;
}

export const apiClient = {
  getHealth: () => requestJson<HealthResponse>("/api/health"),

  getDashboardOverview: (corpusId = "shakespeare", experimentId?: string | null) => {
    const params = new URLSearchParams({ corpus_id: corpusId });
    if (experimentId) params.set("experiment_id", experimentId);
    return requestJson<DashboardOverview>(`/api/dashboard/overview?${params.toString()}`);
  },

  getCorpora: () => requestJson<{ corpora: CorpusInfo[] }>("/api/dataset/corpora"),

  uploadCorpusJson: (name: string, content: string) =>
    requestJson<{ corpus_id: string; statistics: DatasetStatistics }>("/api/dataset/upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, content }),
    }),

  uploadCorpusFile: (file: File, name?: string) => {
    const formData = new FormData();
    formData.append("file", file);
    if (name) formData.append("name", name);
    return requestJson<{ corpus_id: string; statistics: DatasetStatistics }>("/api/dataset/upload", {
      method: "POST",
      body: formData,
    });
  },

  getDatasetStatistics: (corpusId: string, seqLen: number, stride: number, lowercase: boolean) => {
    const params = new URLSearchParams({
      corpus_id: corpusId,
      seq_len: String(seqLen),
      stride: String(stride),
      lowercase: String(lowercase),
    });
    return requestJson<DatasetStatistics>(`/api/dataset/statistics?${params.toString()}`);
  },

  getVocabulary: (corpusId: string, experimentId?: string | null, lowercase = true) => {
    const params = new URLSearchParams({
      corpus_id: corpusId,
      lowercase: String(lowercase),
      limit: "200",
    });
    if (experimentId) params.set("experiment_id", experimentId);
    return requestJson<{
      corpus_id: string;
      experiment_id: string | null;
      statistics: DatasetStatistics["tokenizer_stats"];
      entries: Array<{ id: number; token: string; frequency: number; is_special: boolean }>;
    }>(`/api/tokenizer/vocabulary?${params.toString()}`);
  },

  encodeText: (payload: {
    text: string;
    corpus_id: string;
    experiment_id?: string | null;
    lowercase: boolean;
    add_bos?: boolean;
    add_eos?: boolean;
  }) =>
    requestJson<TokenizerEncodeResponse>("/api/tokenizer/encode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  decodeIds: (payload: { token_ids: number[]; corpus_id: string; experiment_id?: string | null; lowercase: boolean }) =>
    requestJson<{ token_ids: number[]; tokens: string[]; decoded_text: string }>("/api/tokenizer/decode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  getModelArchitecture: (experimentId?: string | null, corpusId = "shakespeare") => {
    const params = new URLSearchParams({ corpus_id: corpusId });
    if (experimentId) params.set("experiment_id", experimentId);
    return requestJson<ModelArchitectureResponse>(`/api/model/architecture?${params.toString()}`);
  },

  startTraining: (payload: {
    corpus_id: string;
    epochs: number;
    batch_size: number;
    learning_rate: number;
    weight_decay: number;
    seq_len: number;
    stride: number;
    grad_clip: number;
    early_stopping_patience: number;
    lowercase: boolean;
  }) =>
    requestJson<{ experiment_id: string; status: TrainingStatus }>("/api/train/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  stopTraining: () =>
    requestJson<{ stopped: boolean; message: string; status: TrainingStatus }>("/api/train/stop", {
      method: "POST",
    }),

  getTrainingStatus: () => requestJson<TrainingStatus>("/api/train/status"),

  getTrainingHistory: (experimentId?: string | null) => {
    const params = new URLSearchParams();
    if (experimentId) params.set("experiment_id", experimentId);
    const qs = params.toString();
    return requestJson<{ experiment_id: string | null; history: EpochRecord[] }>(
      `/api/train/history${qs ? `?${qs}` : ""}`
    );
  },

  evaluateModel: (experimentId?: string | null, forceRecompute = false) => {
    const params = new URLSearchParams({ force_recompute: String(forceRecompute) });
    if (experimentId) params.set("experiment_id", experimentId);
    return requestJson<EvaluationResponse>(`/api/evaluate?${params.toString()}`);
  },

  predictNextToken: (payload: {
    prompt: string;
    experiment_id?: string | null;
    strategy: "greedy" | "sampling";
    temperature: number;
    top_k: number;
  }) =>
    requestJson<NextTokenResponse>("/api/predict/next-token", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  generateText: (payload: {
    prompt: string;
    experiment_id?: string | null;
    max_new_tokens: number;
    strategy: "greedy" | "sampling";
    temperature: number;
    top_k: number;
  }) =>
    requestJson<GenerateResponse>("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  visualizeAttention: (payload: { prompt: string; experiment_id?: string | null }) =>
    requestJson<AttentionVisualizeResponse>("/api/attention/visualize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  getExperiments: () => requestJson<{ experiments: ExperimentSummary[] }>("/api/experiments"),
};

export function createTrainingWebSocket(experimentId: string): WebSocket {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const host = window.location.host;
  return new WebSocket(`${protocol}//${host}/ws/training/${encodeURIComponent(experimentId)}`);
}
