import React, { useState } from "react";
import {
  Activity,
  BookOpen,
  Cpu,
  Database,
  Eye,
  FlaskConical,
  LayoutDashboard,
  Menu,
  Play,
  Sparkles,
  Terminal,
  X,
} from "lucide-react";
import type { ExperimentSummary, HealthResponse, NavModuleId } from "../types/api";
import { StatusBadge } from "./StatusBadge";

interface NavItem {
  id: NavModuleId;
  label: string;
  icon: React.FC<{ className?: string }>;
}

export const NAV_ITEMS: NavItem[] = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "dataset", label: "Dataset & Tokenizer", icon: Database },
  { id: "architecture", label: "Architecture Studio", icon: Cpu },
  { id: "attention", label: "Self-Attention", icon: Eye },
  { id: "training", label: "Training Center", icon: Activity },
  { id: "evaluation", label: "Model Evaluation", icon: FlaskConical },
  { id: "playground", label: "Next-Token Playground", icon: Terminal },
  { id: "generation", label: "Generation Workspace", icon: Sparkles },
  { id: "handbook", label: "Research Handbook", icon: BookOpen },
];

interface LayoutProps {
  activeModule: NavModuleId;
  onSelectModule: (id: NavModuleId) => void;
  health: HealthResponse | null;
  experiments: ExperimentSummary[];
  selectedExperimentId: string | null;
  onSelectExperiment: (id: string | null) => void;
  children: React.ReactNode;
}

export const Layout: React.FC<LayoutProps> = ({
  activeModule,
  onSelectModule,
  health,
  experiments,
  selectedExperimentId,
  onSelectExperiment,
  children,
}) => {
  const [mobileOpen, setMobileOpen] = useState(false);

  const renderSidebarContent = () => (
    <div className="flex h-full flex-col justify-between p-4">
      <div>
        <div className="mb-6 flex items-center gap-3 px-2">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-cyan-400/30 bg-gradient-to-br from-cyan-500/20 to-violet-500/20 text-cyan-300">
            <Cpu className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-sm font-semibold tracking-tight text-slate-100">
              Transformer Studio
            </h1>
            <p className="text-[11px] text-slate-400">Decoder-Only Research Lab</p>
          </div>
        </div>

        <nav className="space-y-1" aria-label="Primary Navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeModule === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  onSelectModule(item.id);
                  setMobileOpen(false);
                }}
                className={`flex w-full items-center gap-3 rounded-lg px-3 py-2 text-left text-sm transition-colors ${
                  active
                    ? "border border-cyan-500/30 bg-cyan-500/10 font-medium text-cyan-200"
                    : "border border-transparent text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
                }`}
              >
                <Icon className={`h-4 w-4 shrink-0 ${active ? "text-cyan-400" : "text-slate-500"}`} />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      <div className="space-y-3 border-t border-slate-800/80 pt-4">
        <div>
          <label className="mb-1 block text-[11px] font-medium uppercase tracking-wider text-slate-500">
            Active Checkpoint
          </label>
          <select
            value={selectedExperimentId ?? ""}
            onChange={(e) => onSelectExperiment(e.target.value || null)}
            className="w-full rounded-lg border border-slate-700/70 bg-navyPanel px-2.5 py-1.5 text-xs text-slate-200 focus:border-cyan-500/50 focus:outline-none"
          >
            {experiments.length === 0 ? (
              <option value="">No trained runs yet</option>
            ) : (
              experiments.map((exp) => (
                <option key={exp.experiment_id} value={exp.experiment_id}>
                  {exp.corpus_id} · {exp.experiment_id.slice(-11)}
                </option>
              ))
            )}
          </select>
        </div>

        <div className="rounded-lg border border-slate-800 bg-navyPanel/60 p-2.5 text-xs">
          <div className="flex items-center justify-between">
            <span className="text-slate-400">PyTorch Engine</span>
            <StatusBadge status={health ? health.status : "offline"} />
          </div>
          {health && (
            <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-500">
              <span>v{health.pytorch_version.split("+")[0]}</span>
              <span className="font-mono uppercase">{health.device}</span>
            </div>
          )}
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-charcoal text-slate-100">
      {/* Desktop sidebar */}
      <aside className="hidden w-64 shrink-0 border-r border-slate-800/80 bg-navyCard/70 lg:block">
        <div className="sticky top-0 h-screen overflow-y-auto">{renderSidebarContent()}</div>
      </aside>

      {/* Mobile sidebar drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-black/70 backdrop-blur-sm"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative z-10 w-64 border-r border-slate-800 bg-navyCard">
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              className="absolute right-3 top-3 rounded-lg p-1 text-slate-400 hover:text-slate-100"
              aria-label="Close navigation"
            >
              <X className="h-5 w-5" />
            </button>
            {renderSidebarContent()}
          </aside>
        </div>
      )}

      {/* Main content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex items-center justify-between border-b border-slate-800/80 bg-charcoal/85 px-4 py-3 backdrop-blur-md lg:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-slate-800 p-1.5 text-slate-300 hover:bg-slate-800 lg:hidden"
              aria-label="Open navigation"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div>
              <h2 className="text-sm font-semibold text-slate-100 sm:text-base">
                {NAV_ITEMS.find((i) => i.id === activeModule)?.label}
              </h2>
              <p className="hidden text-xs text-slate-400 sm:block">
                Transformer Intelligence Studio · 128d · 4 Heads · 2 Pre-LN Blocks · Seq Len 32
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {health?.training_active && (
              <button
                type="button"
                onClick={() => onSelectModule("training")}
                className="inline-flex items-center gap-1.5 rounded-full border border-cyan-500/40 bg-cyan-500/15 px-3 py-1 text-xs font-medium text-cyan-200"
              >
                <Play className="h-3 w-3 animate-pulse" />
                Training Live
              </button>
            )}
            <StatusBadge status={health ? "online" : "offline"} label={health ? "API Connected" : "API Offline"} />
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 p-4 lg:p-6">{children}</main>
      </div>
    </div>
  );
};
