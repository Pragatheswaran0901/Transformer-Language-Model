import React from "react";

interface StatusBadgeProps {
  status: string;
  label?: string;
}

export const StatusBadge: React.FC<StatusBadgeProps> = ({ status, label }) => {
  const normalized = status.toLowerCase();
  let classes = "border-slate-600/40 bg-slate-800/70 text-slate-300";
  let dot = "bg-slate-400";

  if (["healthy", "online", "completed", "ready"].includes(normalized)) {
    classes = "border-emerald-500/30 bg-emerald-500/10 text-emerald-300";
    dot = "bg-emerald-400";
  } else if (["running", "starting", "stopping"].includes(normalized)) {
    classes = "border-cyan-500/30 bg-cyan-500/10 text-cyan-300";
    dot = "bg-cyan-400 animate-pulse";
  } else if (["untrained", "idle", "stopped"].includes(normalized)) {
    classes = "border-amber-500/30 bg-amber-500/10 text-amber-300";
    dot = "bg-amber-400";
  } else if (["failed", "error", "offline"].includes(normalized)) {
    classes = "border-rose-500/30 bg-rose-500/10 text-rose-300";
    dot = "bg-rose-400";
  }

  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${classes}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${dot}`} />
      {label ?? status}
    </span>
  );
};
