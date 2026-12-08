import React from "react";
import type { LucideIcon } from "lucide-react";

interface MetricCardProps {
  label: string;
  value: string | number;
  sublabel?: string;
  icon?: LucideIcon;
  accent?: "cyan" | "violet" | "emerald" | "amber" | "slate";
}

const ACCENT_CLASSES: Record<NonNullable<MetricCardProps["accent"]>, string> = {
  cyan: "text-cyan-400 border-cyan-500/20 bg-cyan-500/10",
  violet: "text-violet-400 border-violet-500/20 bg-violet-500/10",
  emerald: "text-emerald-400 border-emerald-500/20 bg-emerald-500/10",
  amber: "text-amber-400 border-amber-500/20 bg-amber-500/10",
  slate: "text-slate-300 border-slate-500/20 bg-slate-500/10",
};

export const MetricCard: React.FC<MetricCardProps> = ({
  label,
  value,
  sublabel,
  icon: Icon,
  accent = "cyan",
}) => {
  return (
    <div className="glass-card rounded-xl p-4 transition-colors hover:border-cyan-500/30">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">{label}</p>
          <p className="mt-1.5 font-mono text-2xl font-semibold text-slate-100">{value}</p>
          {sublabel && <p className="mt-1 text-xs text-slate-400">{sublabel}</p>}
        </div>
        {Icon && (
          <div className={`rounded-lg border p-2 ${ACCENT_CLASSES[accent]}`}>
            <Icon className="h-4 w-4" />
          </div>
        )}
      </div>
    </div>
  );
};
