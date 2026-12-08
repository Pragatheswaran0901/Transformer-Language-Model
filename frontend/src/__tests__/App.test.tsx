import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";

const mockFetch = vi.fn();

beforeEach(() => {
  vi.stubGlobal("fetch", mockFetch);
  mockFetch.mockImplementation(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url.includes("/api/health")) {
      return {
        ok: true,
        json: async () => ({
          status: "healthy",
          pytorch_version: "2.14.0",
          cuda_available: false,
          device: "cpu",
          training_active: false,
        }),
      };
    }
    if (url.includes("/api/experiments")) {
      return { ok: true, json: async () => ({ experiments: [] }) };
    }
    if (url.includes("/api/dashboard/overview")) {
      return {
        ok: true,
        json: async () => ({
          backend_status: "online",
          model_status: "untrained",
          active_experiment_id: null,
          corpus_id: "shakespeare",
          vocab_size: 420,
          training_samples: 810,
          validation_samples: 150,
          test_samples: 150,
          total_parameters: 503296,
          epochs_completed: 0,
          current_training_loss: null,
          validation_loss: null,
          perplexity: null,
          top1_accuracy: null,
          top5_accuracy: null,
          training_active: false,
          recent_history: [],
          recent_experiments: [],
        }),
      };
    }
    return { ok: true, json: async () => ({}) };
  });
});

describe("Transformer Intelligence Studio App", () => {
  it("renders all 9 navigation modules and dashboard overview metrics", async () => {
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText("420")).toBeInTheDocument();
      expect(screen.getByText(/5.?03.?296/)).toBeInTheDocument();
    });

    const expectedNavLabels = [
      "Dashboard",
      "Dataset & Tokenizer",
      "Architecture Studio",
      "Self-Attention",
      "Training Center",
      "Model Evaluation",
      "Next-Token Playground",
      "Generation Workspace",
      "Research Handbook",
    ];
    for (const label of expectedNavLabels) {
      expect(screen.getAllByText(label).length).toBeGreaterThanOrEqual(1);
    }
  });

  it("navigates to Research Handbook and filters topics", async () => {
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: /Research Handbook/i }));
    await waitFor(() => {
      expect(screen.getByText("Transformer Research & Mathematics Handbook")).toBeInTheDocument();
    });

    const searchInput = screen.getByPlaceholderText(/Filter topics/i);
    fireEvent.change(searchInput, { target: { value: "Causal" } });
    expect(screen.getByText("Causal Masking")).toBeInTheDocument();
  });
});
