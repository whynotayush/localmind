// Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

interface StatusBadgeProps {
  status: string;
}

const STATUS_STYLE: Record<string, { className: string; label: string }> = {
  indexed: { className: "badge-success", label: "Indexed" },
  completed: { className: "badge-success", label: "Completed" },
  online: { className: "badge-success", label: "Online" },
  running: { className: "badge-info", label: "Running" },
  processing: { className: "badge-info", label: "Processing" },
  queued: { className: "badge-warning", label: "Queued" },
  duplicate: { className: "badge-warning", label: "Duplicate" },
  interrupted: { className: "badge-warning", label: "Interrupted" },
  offline: { className: "badge-warning", label: "Offline" },
  failed: { className: "badge-danger", label: "Failed" },
};

export function StatusBadge({ status }: StatusBadgeProps) {
  const key = status.toLowerCase();
  const cfg = STATUS_STYLE[key] ?? { className: "badge-neutral", label: status };
  return <span className={`badge ${cfg.className}`}>{cfg.label}</span>;
}
