// Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

import { useCallback, useEffect, useState } from "react";
import { Activity, Cpu, Database, FileText, Layers, RefreshCw, Sparkles } from "lucide-react";
import { api } from "../api/client";
import type { StatsResponse } from "../api/types";
import type { NavTab } from "../components/Layout";
import { StatusBadge } from "../components/StatusBadge";

interface DashboardPageProps {
  onNavigate: (tab: NavTab) => void;
  onStatsUpdated: (stats: StatsResponse) => void;
}

export function DashboardPage({ onNavigate, onStatsUpdated }: DashboardPageProps) {
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.getStats();
      setStats(data);
      onStatsUpdated(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load dashboard stats");
    } finally {
      setLoading(false);
    }
  }, [onStatsUpdated]);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="stack-md">
      <div className="page-header">
        <div>
          <h1 className="page-title">Dashboard</h1>
          <p className="page-subtitle">
            Local-first knowledge index, CPU embedding engine, and Ollama generation status.
          </p>
        </div>
        <div className="row-gap">
          <button type="button" className="btn" onClick={() => void load()} disabled={loading}>
            <RefreshCw size={15} />
            <span>Refresh</span>
          </button>
          <button type="button" className="btn btn-primary" onClick={() => onNavigate("library")}>
            <FileText size={15} />
            <span>Upload Documents</span>
          </button>
        </div>
      </div>

      {error && <div className="alert alert-danger">{error}</div>}

      {stats && (
        <>
          {!stats.embedding.compatible_with_index && stats.embedding.mismatch_reason && (
            <div className="alert alert-warning">
              <div>
                <strong>Embedding Model Mismatch:</strong> {stats.embedding.mismatch_reason}{" "}
                <button
                  type="button"
                  className="btn btn-sm"
                  style={{ marginLeft: 8 }}
                  onClick={() => onNavigate("settings")}
                >
                  Manage Index in Settings
                </button>
              </div>
            </div>
          )}

          <div className="grid-4">
            <div className="card">
              <div className="stat-label">Indexed Documents</div>
              <div className="stat-value">{stats.counts.indexed_documents}</div>
              <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 4 }}>
                {stats.counts.total_documents} total • {stats.counts.failed_documents} failed
              </div>
            </div>

            <div className="card">
              <div className="stat-label">Collections</div>
              <div className="stat-value">{stats.counts.total_collections}</div>
              <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 4 }}>
                Organized knowledge spaces
              </div>
            </div>

            <div className="card">
              <div className="stat-label">Indexed Chunks</div>
              <div className="stat-value">{stats.counts.total_chunks}</div>
              <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 4 }}>
                {stats.vector_index.count} vectors ({stats.vector_index.dimension}d)
              </div>
            </div>

            <div className="card">
              <div className="stat-label">Keyword Index</div>
              <div className="stat-value" style={{ fontSize: 20, marginTop: 10 }}>
                {stats.counts.fts5_available ? "SQLite FTS5" : "BM25 Fallback"}
              </div>
              <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 6 }}>
                {(stats.counts.total_bytes / 1024).toFixed(1)} KB indexed source files
              </div>
            </div>
          </div>

          <div className="grid-2">
            <div className="card stack-sm">
              <h2 className="card-title">
                <Cpu size={16} /> Embedding Engine
              </h2>
              <div className="row-between">
                <span>Provider</span>
                <span className="mono">{stats.embedding.provider}</span>
              </div>
              <div className="row-between">
                <span>Active Model</span>
                <span className="mono">{stats.embedding.model_name}</span>
              </div>
              <div className="row-between">
                <span>Dimensions</span>
                <span>{stats.embedding.dimension}</span>
              </div>
              <div className="row-between">
                <span>Local Cache Status</span>
                <StatusBadge
                  status={stats.embedding.available_locally ? "online" : "offline"}
                />
              </div>
              <div style={{ marginTop: 6 }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => onNavigate("settings")}
                >
                  Configure Embeddings
                </button>
              </div>
            </div>

            <div className="card stack-sm">
              <h2 className="card-title">
                <Sparkles size={16} /> Local LLM Availability
              </h2>
              <div className="row-between">
                <span>Provider</span>
                <span className="mono">{stats.llm.provider}</span>
              </div>
              <div className="row-between">
                <span>Selected Model</span>
                <span className="mono">{stats.llm.selected_model}</span>
              </div>
              <div className="row-between">
                <span>Connection Status</span>
                <StatusBadge status={stats.llm.available ? "online" : "offline"} />
              </div>
              {stats.llm.error && (
                <div style={{ fontSize: 12, color: "var(--text-muted)" }}>{stats.llm.error}</div>
              )}
              <div className="row-gap" style={{ marginTop: 6 }}>
                <button type="button" className="btn btn-sm" onClick={() => onNavigate("ask")}>
                  Open Ask AI
                </button>
                <button type="button" className="btn btn-sm" onClick={() => onNavigate("search")}>
                  Open Hybrid Search
                </button>
              </div>
            </div>
          </div>

          <div className="grid-2">
            <div className="card stack-sm">
              <h2 className="card-title">
                <Layers size={16} /> Collections
              </h2>
              {stats.collections.map((c) => (
                <div
                  key={c.id}
                  className="row-between"
                  style={{ padding: "8px 0", borderBottom: "1px solid var(--border)" }}
                >
                  <div>
                    <div style={{ fontWeight: 600 }}>{c.name}</div>
                    <div style={{ fontSize: 12, color: "var(--text-muted)" }}>{c.description}</div>
                  </div>
                  <div className="badge badge-neutral">
                    {c.document_count} docs • {c.chunk_count} chunks
                  </div>
                </div>
              ))}
            </div>

            <div className="card stack-sm">
              <h2 className="card-title">
                <Activity size={16} /> Recent Indexing Activity
              </h2>
              {stats.recent_jobs.length === 0 ? (
                <div style={{ fontSize: 13, color: "var(--text-muted)" }}>
                  No indexing jobs recorded yet. Upload documents in Knowledge Library to begin.
                </div>
              ) : (
                stats.recent_jobs.slice(0, 6).map((job) => (
                  <div
                    key={job.id}
                    className="row-between"
                    style={{ padding: "8px 0", borderBottom: "1px solid var(--border)" }}
                  >
                    <div style={{ minWidth: 0 }}>
                      <div style={{ fontSize: 13, fontWeight: 600 }}>{job.message}</div>
                      {job.error_message && (
                        <div style={{ fontSize: 12, color: "var(--danger)" }}>
                          {job.error_message}
                        </div>
                      )}
                    </div>
                    <StatusBadge status={job.status} />
                  </div>
                ))
              )}
            </div>
          </div>

          <div className="card row-between">
            <div className="row-gap">
              <Database size={18} />
              <div>
                <div style={{ fontWeight: 600 }}>Retrieval Ready Independently of LLM</div>
                <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
                  Upload, index, and perform semantic, keyword, or RRF hybrid search even without an
                  LLM installed.
                </div>
              </div>
            </div>
            <button type="button" className="btn" onClick={() => onNavigate("search")}>
              Search Knowledge
            </button>
          </div>
        </>
      )}
    </div>
  );
}
