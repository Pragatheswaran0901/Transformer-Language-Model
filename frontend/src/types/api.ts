export type NavModuleId =
  | "dashboard"
  | "dataset"
  | "architecture"
  | "attention"
  | "training"
  | "evaluation"
  | "playground"
  | "generation"
  | "handbook";

export interface HealthResponse {
  status: string;
  pytorch_version: string;
  cuda_available: boolean;
  device: string;
  training_active: boolean;
}

export interface ExperimentSummary {
  experiment_id: string;
  corpus_id: string;
  status: string;
  created_at: string;
  updated_at: string;
  epochs_completed: number;
  target_epochs: number;
  best_epoch: number | null;
  best_val_loss: number | null;
  latest_train_loss: number | null;
  latest_val_loss: number | null;
  latest_perplexity: number | null;
  latest_top1_accuracy: number | null;
  latest_top5_accuracy: number | null;
  vocab_size: number;
  total_parameters: number | null;
  train_samples: number;
  val_samples: number;
  test_samples: number;
  device: string;
  has_best_checkpoint?: boolean;
  has_evaluation?: boolean;
}

export interface EpochRecord {
  epoch: number;
  train_loss: number;
  val_loss: number;
  perplexity: number;
  top1_accuracy: number;
  top5_accuracy: number;
  learning_rate: number;
  epoch_duration: number;
  is_best: boolean;
}

export interface DashboardOverview {
  backend_status: string;
  model_status: string;
  active_experiment_id: string | null;
  corpus_id: string;
  vocab_size: number;
  training_samples: number;
  validation_samples: number;
  test_samples: number;
  total_parameters: number;
  epochs_completed: number;
  current_training_loss: number | null;
  validation_loss: number | null;
  perplexity: number | null;
  top1_accuracy: number | null;
  top5_accuracy: number | null;
  training_active: boolean;
  recent_history: EpochRecord[];
  recent_experiments: ExperimentSummary[];
}

export interface CorpusInfo {
  id: string;
  name: string;
  description: string;
  source: string;
  char_count: number;
  word_count: number;
  line_count: number;
}

export interface DatasetStatistics {
  corpus_id: string;
  char_count: number;
  word_count: number;
  token_count: number;
  vocab_size: number;
  lowercase: boolean;
  seq_len: number;
  stride: number;
  preview_text: string;
  splits: {
    train: { chars: number; tokens: number; samples: number; unknown_tokens: number };
    validation: { chars: number; tokens: number; samples: number; unknown_tokens: number };
    test: { chars: number; tokens: number; samples: number; unknown_tokens: number };
  };
  tokenizer_stats: {
    vocab_size: number;
    special_tokens: string[];
    unique_corpus_tokens: number;
    total_corpus_tokens: number;
    lowercase: boolean;
    unknown_token_count: number;
    top_tokens: Array<{ token: string; id: number; frequency: number; in_vocab: boolean }>;
  };
  sliding_window_previews: Array<{
    index: number;
    input_ids: number[];
    target_ids: number[];
    input_tokens: string[];
    target_tokens: string[];
  }>;
}

export interface TokenizerEncodeResponse {
  original_text: string;
  normalized_text: string;
  lowercase: boolean;
  token_count: number;
  unknown_count: number;
  tokens: string[];
  token_ids: number[];
  encoded_ids_with_special: number[];
  vocab_size: number;
  items: Array<{
    position: number;
    token: string;
    token_id: number;
    is_special: boolean;
    is_unknown: boolean;
    frequency: number;
    start: number;
    end: number;
  }>;
}

export interface ArchitectureComponent {
  id: string;
  name: string;
  stage: number;
  block?: number;
  input_shape: string;
  output_shape: string;
  parameters: number;
  equation: string;
  implementation: string;
  explanation: string;
}

export interface ModelArchitectureResponse {
  experiment_id: string | null;
  config: {
    vocab_size: number;
    d_model: number;
    n_heads: number;
    d_head: number;
    n_layers: number;
    d_ff: number;
    max_seq_len: number;
    dropout: number;
    norm_first: boolean;
    activation: string;
    positional_encoding: string;
  };
  parameter_summary: {
    total_parameters: number;
    trainable_parameters: number;
    non_trainable_parameters: number;
    breakdown: Array<{
      name: string;
      parameters: number;
      shape?: string;
      details?: Record<string, number>;
    }>;
  };
  components: ArchitectureComponent[];
}

export interface TrainingStatus {
  status: string;
  experiment_id: string | null;
  corpus_id: string | null;
  current_epoch: number;
  total_epochs: number;
  batch_progress: number;
  train_loss: number | null;
  val_loss: number | null;
  perplexity: number | null;
  top1_accuracy: number | null;
  top5_accuracy: number | null;
  learning_rate: number | null;
  epoch_duration: number | null;
  best_val_loss: number | null;
  best_epoch: number | null;
  early_stopped: boolean;
  error: string | null;
}

export interface EvaluationResponse {
  experiment_id: string;
  corpus_id: string;
  best_epoch: number | null;
  cross_entropy_loss: number;
  perplexity: number;
  top1_accuracy: number;
  top3_accuracy: number;
  top5_accuracy: number;
  evaluated_tokens: number;
  evaluated_samples: number;
  prediction_examples: Array<{
    context_tokens: string[];
    context_text: string;
    expected_token: string;
    expected_id: number;
    expected_probability: number;
    predicted_token: string;
    predicted_id: number;
    predicted_probability: number;
    is_correct: boolean;
  }>;
  incorrect_predictions: Array<{
    context_tokens: string[];
    context_text: string;
    expected_token: string;
    expected_id: number;
    expected_probability: number;
    predicted_token: string;
    predicted_id: number;
    predicted_probability: number;
    is_correct: boolean;
  }>;
}

export interface NextTokenCandidate {
  rank: number;
  token_id: number;
  token: string;
  raw_logit: number;
  probability: number;
  sampling_probability: number;
}

export interface NextTokenResponse {
  experiment_id: string;
  prompt: string;
  context_tokens: string[];
  context_ids: number[];
  truncated: boolean;
  strategy: string;
  temperature: number;
  top_k: number;
  selected_token: string;
  selected_token_id: number;
  selected_probability: number;
  appended_text: string;
  candidates: NextTokenCandidate[];
}

export interface GenerationStepTrace {
  step: number;
  context_tokens: string[];
  window_length: number;
  selected_token: string;
  selected_token_id: number;
  selected_probability: number;
  candidates: Array<{
    token_id: number;
    token: string;
    probability: number;
    sampling_probability: number;
    raw_logit: number;
  }>;
  duration_ms: number;
}

export interface GenerateResponse {
  experiment_id: string;
  prompt: string;
  prompt_tokens: string[];
  prompt_truncated: boolean;
  generated_tokens: string[];
  generated_text: string;
  full_text: string;
  strategy: string;
  temperature: number;
  top_k: number;
  max_seq_len: number;
  total_duration_ms: number;
  trace: GenerationStepTrace[];
}

export interface AttentionHeadPayload {
  head: number;
  weights: number[][];
  raw_scores: number[][];
  q_norms: number[];
  k_norms: number[];
  v_norms: number[];
}

export interface AttentionBlockPayload {
  block: number;
  average_weights: number[][];
  causal_mask: boolean[][];
  heads: AttentionHeadPayload[];
}

export interface AttentionVisualizeResponse {
  experiment_id: string;
  prompt: string;
  tokens: string[];
  token_ids: number[];
  seq_len: number;
  max_seq_len: number;
  truncated: boolean;
  n_blocks: number;
  n_heads: number;
  d_head: number;
  blocks: AttentionBlockPayload[];
}
