import React, { useEffect, useState } from "react";
import { ArrowDown, Cpu, Layers } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiClient } from "../api/client";
import type { ArchitectureComponent, ModelArchitectureResponse } from "../types/api";

interface ArchitectureStudioPageProps {
  selectedExperimentId: string | null;
}

export const ArchitectureStudioPage: React.FC<ArchitectureStudioPageProps> = ({
  selectedExperimentId,
}) => {
  const [arch, setArch] = useState<ModelArchitectureResponse | null>(null);
  const [selectedComponent, setSelectedComponent] = useState<ArchitectureComponent | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const load = async () => {
      setLoading(true);
      setError(null);
      try {
        const res = await apiClient.getModelArchitecture(selectedExperimentId);
        setArch(res);
        setSelectedComponent(res.components[0] ?? null);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load architecture");
      } finally {
        setLoading(false);
      }
    };
    void load();
  }, [selectedExperimentId]);

  if (loading) {
    return <div className="glass-card rounded-xl p-8 text-center text-sm text-slate-400">Inspecting PyTorch model graph...</div>;
  }

  if (error || !arch) {
    return <div className="glass-card rounded-xl p-6 text-sm text-rose-300">{error}</div>;
  }

  const paramChartData = arch.parameter_summary.breakdown.map((b) => ({
    name: b.name.replace("Transformer ", ""),
    parameters: b.parameters,
  }));

  return (
    <div className="space-y-6">
      {/* Architecture Spec Strip */}
      <div className="glass-card grid grid-cols-2 gap-4 rounded-xl p-4 sm:grid-cols-4 lg:grid-cols-7">
        <div>
          <p className="text-[11px] uppercase text-slate-400">d_model</p>
          <p className="font-mono text-lg font-semibold text-cyan-300">{arch.config.d_model}</p>
        </div>
        <div>
          <p className="text-[11px] uppercase text-slate-400">Heads</p>
          <p className="font-mono text-lg font-semibold text-violet-300">{arch.config.n_heads}</p>
        </div>
        <div>
          <p className="text-[11px] uppercase text-slate-400">d_head</p>
          <p className="font-mono text-lg font-semibold text-slate-100">{arch.config.d_head}</p>
        </div>
        <div>
          <p className="text-[11px] uppercase text-slate-400">Blocks</p>
          <p className="font-mono text-lg font-semibold text-slate-100">{arch.config.n_layers}</p>
        </div>
        <div>
          <p className="text-[11px] uppercase text-slate-400">d_ff</p>
          <p className="font-mono text-lg font-semibold text-slate-100">{arch.config.d_ff}</p>
        </div>
        <div>
          <p className="text-[11px] uppercase text-slate-400">Max Seq Len</p>
          <p className="font-mono text-lg font-semibold text-slate-100">{arch.config.max_seq_len}</p>
        </div>
        <div>
          <p className="text-[11px] uppercase text-slate-400">Parameters</p>
          <p className="font-mono text-lg font-semibold text-emerald-300">
            {arch.parameter_summary.total_parameters.toLocaleString()}
          </p>
        </div>
      </div>

      {/* Interactive Diagram + Component Inspector */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="glass-card rounded-xl p-5 lg:col-span-6">
          <div className="mb-4 flex items-center justify-between">
            <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Layers className="h-4 w-4 text-cyan-400" />
              Interactive Decoder-Only Pipeline
            </h3>
            <span className="text-xs text-slate-400">Click any stage to inspect</span>
          </div>

          <div className="space-y-2">
            {arch.components.map((comp, idx) => {
              const isSelected = selectedComponent?.id === comp.id;
              return (
                <React.Fragment key={comp.id}>
                  <button
                    type="button"
                    onClick={() => setSelectedComponent(comp)}
                    className={`flex w-full items-center justify-between rounded-lg border px-3.5 py-2.5 text-left transition-colors ${
                      isSelected
                        ? "border-cyan-400/60 bg-cyan-500/15 text-cyan-100"
                        : "border-slate-800 bg-navyPanel/70 text-slate-300 hover:border-slate-700"
                    }`}
                  >
                    <div>
                      <div className="text-xs font-semibold">{comp.name}</div>
                      <div className="mt-0.5 font-mono text-[11px] text-slate-400">
                        {comp.input_shape} → {comp.output_shape}
                      </div>
                    </div>
                    <span className="rounded bg-slate-900/80 px-2 py-0.5 font-mono text-[11px] text-violet-300">
                      {comp.parameters.toLocaleString()} params
                    </span>
                  </button>
                  {idx < arch.components.length - 1 && (
                    <div className="flex justify-center">
                      <ArrowDown className="h-3.5 w-3.5 text-slate-600" />
                    </div>
                  )}
                </React.Fragment>
              );
            })}
          </div>
        </div>

        <div className="space-y-6 lg:col-span-6">
          {selectedComponent && (
            <div className="glass-card rounded-xl p-5">
              <div className="flex items-center justify-between">
                <h4 className="flex items-center gap-2 text-base font-semibold text-slate-100">
                  <Cpu className="h-4 w-4 text-violet-400" />
                  {selectedComponent.name}
                </h4>
                <span className="rounded-full border border-violet-500/30 bg-violet-500/10 px-2.5 py-0.5 font-mono text-xs text-violet-300">
                  {selectedComponent.parameters.toLocaleString()} params
                </span>
              </div>

              <div className="mt-4 space-y-4 text-xs">
                <div>
                  <p className="font-semibold uppercase tracking-wider text-slate-400">Mathematical Equation</p>
                  <pre className="mt-1.5 overflow-x-auto rounded-lg border border-slate-800 bg-charcoal p-3 font-mono text-cyan-300">
                    {selectedComponent.equation}
                  </pre>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="rounded-lg border border-slate-800 bg-navyPanel/60 p-3">
                    <p className="text-[11px] uppercase text-slate-400">Input Tensor</p>
                    <p className="mt-1 font-mono text-sm text-slate-100">{selectedComponent.input_shape}</p>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-navyPanel/60 p-3">
                    <p className="text-[11px] uppercase text-slate-400">Output Tensor</p>
                    <p className="mt-1 font-mono text-sm text-slate-100">{selectedComponent.output_shape}</p>
                  </div>
                </div>

                <div>
                  <p className="font-semibold uppercase tracking-wider text-slate-400">PyTorch Implementation</p>
                  <p className="mt-1 rounded-lg border border-slate-800 bg-navyPanel/60 p-3 font-mono text-slate-200">
                    {selectedComponent.implementation}
                  </p>
                </div>

                <div>
                  <p className="font-semibold uppercase tracking-wider text-slate-400">Role in Transformer</p>
                  <p className="mt-1 leading-relaxed text-slate-300">{selectedComponent.explanation}</p>
                </div>
              </div>
            </div>
          )}

          <div className="glass-card rounded-xl p-5">
            <h4 className="mb-1 text-sm font-semibold text-slate-100">Parameter Distribution by Layer</h4>
            <p className="mb-4 text-xs text-slate-400">
              Exact trainable parameter counts queried from PyTorch modules
            </p>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={paramChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={11} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: "12px" }}
                  />
                  <Bar dataKey="parameters" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
