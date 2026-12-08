import React, { useCallback, useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { apiClient } from "./api/client";
import { Layout } from "./components/Layout";
import { ArchitectureStudioPage } from "./pages/ArchitectureStudioPage";
import { DashboardPage } from "./pages/DashboardPage";
import { DatasetTokenizerPage } from "./pages/DatasetTokenizerPage";
import { GenerationWorkspacePage } from "./pages/GenerationWorkspacePage";
import { ModelEvaluationPage } from "./pages/ModelEvaluationPage";
import { NextTokenPlaygroundPage } from "./pages/NextTokenPlaygroundPage";
import { ResearchHandbookPage } from "./pages/ResearchHandbookPage";
import { SelfAttentionPage } from "./pages/SelfAttentionPage";
import { TrainingCenterPage } from "./pages/TrainingCenterPage";
import type { ExperimentSummary, HealthResponse, NavModuleId } from "./types/api";

export const App: React.FC = () => {
  const [activeModule, setActiveModule] = useState<NavModuleId>("dashboard");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [selectedExperimentId, setSelectedExperimentId] = useState<string | null>(null);

  const syncGlobalState = useCallback(async () => {
    try {
      const [h, expRes] = await Promise.all([
        apiClient.getHealth(),
        apiClient.getExperiments(),
      ]);
      setHealth(h);
      setExperiments(expRes.experiments);
      setSelectedExperimentId((current) => {
        if (current && expRes.experiments.some((e) => e.experiment_id === current)) {
          return current;
        }
        const firstReady = expRes.experiments.find((e) => e.has_best_checkpoint);
        return firstReady?.experiment_id ?? expRes.experiments[0]?.experiment_id ?? null;
      });
    } catch {
      setHealth(null);
    }
  }, []);

  useEffect(() => {
    void syncGlobalState();
    const timer = window.setInterval(() => {
      void syncGlobalState();
    }, 8000);
    return () => window.clearInterval(timer);
  }, [syncGlobalState]);

  const handleTrainingFinished = useCallback(
    (experimentId: string) => {
      setSelectedExperimentId(experimentId);
      void syncGlobalState();
    },
    [syncGlobalState]
  );

  const renderModule = () => {
    switch (activeModule) {
      case "dashboard":
        return (
          <DashboardPage
            selectedExperimentId={selectedExperimentId}
            onSelectExperiment={setSelectedExperimentId}
            onNavigate={setActiveModule}
          />
        );
      case "dataset":
        return <DatasetTokenizerPage />;
      case "architecture":
        return <ArchitectureStudioPage selectedExperimentId={selectedExperimentId} />;
      case "attention":
        return <SelfAttentionPage selectedExperimentId={selectedExperimentId} />;
      case "training":
        return <TrainingCenterPage onTrainingFinished={handleTrainingFinished} />;
      case "evaluation":
        return <ModelEvaluationPage selectedExperimentId={selectedExperimentId} />;
      case "playground":
        return <NextTokenPlaygroundPage selectedExperimentId={selectedExperimentId} />;
      case "generation":
        return <GenerationWorkspacePage selectedExperimentId={selectedExperimentId} />;
      case "handbook":
        return <ResearchHandbookPage />;
      default:
        return null;
    }
  };

  return (
    <Layout
      activeModule={activeModule}
      onSelectModule={setActiveModule}
      health={health}
      experiments={experiments}
      selectedExperimentId={selectedExperimentId}
      onSelectExperiment={setSelectedExperimentId}
    >
      <AnimatePresence mode="wait">
        <motion.div
          key={activeModule}
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -4 }}
          transition={{ duration: 0.16 }}
        >
          {renderModule()}
        </motion.div>
      </AnimatePresence>
    </Layout>
  );
};

export default App;
