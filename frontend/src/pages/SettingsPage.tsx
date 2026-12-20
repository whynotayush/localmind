// Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

import { useCallback, useEffect, useState } from "react";
import { Download, HardDrive, RefreshCw, Save, ShieldCheck, Trash2 } from "lucide-react";
import { api } from "../api/client";
import type {
  AppSettings,
  DiagnosticsResponse,
  EmbeddingStatus,
  LLMConnectionStatus,
} from "../api/types";
import { StatusBadge } from "../components/StatusBadge";

interface SettingsPageProps {
  onDataChanged: () => void;
}

export function SettingsPage({ onDataChanged }: SettingsPageProps) {
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [embeddingStatus, setEmbeddingStatus] = useState<EmbeddingStatus | null>(null);
  const [llmStatus, setLlmStatus] = useState<LLMConnectionStatus | null>(null);
  const [installedOllamaModels, setInstalledOllamaModels] = useState<string[]>([]);
  const [diagnostics, setDiagnostics] = useState<DiagnosticsResponse | null>(null);

  const [saving, setSaving] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setError(null);
    try {
      const [s, emb, llm, diag] = await Promise.all([
        api.getSettings(),
        api.getEmbeddingStatus(),
        api.getLLMStatus(),
        api.getDiagnostics(),
      ]);
      setSettings(s);
      setEmbeddingStatus(emb);
      setLlmStatus(llm.connection);
      setInstalledOllamaModels(llm.models.map((m) => m.name));
      setDiagnostics(diag);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load settings");
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!settings) return;
    setSaving(true);
    setError(null);
    setMessage(null);
    try {
      const res = await api.updateSettings({
        chunk_size: settings.chunk_size,
        chunk_overlap: settings.chunk_overlap,
        min_chunk_chars: settings.min_chunk_chars,
        embedding_provider: settings.embedding_provider,
        embedding_model: settings.embedding_model,
        embedding_auto_download: settings.embedding_auto_download,
        embedding_batch_size: settings.embedding_batch_size,
        semantic_candidates: settings.semantic_candidates,
        keyword_candidates: settings.keyword_candidates,
        rrf_k: settings.rrf_k,
        final_top_k: settings.final_top_k,
        reranker_enabled: settings.reranker_enabled,
        reranker_provider: settings.reranker_provider,
        llm_provider: settings.llm_provider,
        ollama_base_url: settings.ollama_base_url,
        ollama_model: settings.ollama_model,
        llm_temperature: settings.llm_temperature,
        llm_timeout_seconds: settings.llm_timeout_seconds,
        max_context_chars: settings.max_context_chars,
        log_content: settings.log_content,
      });
      setSettings(res.settings);
      setEmbeddingStatus(res.embedding);
      setMessage("Settings saved and persisted to SQLite.");
      await loadAll();
      onDataChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save settings");
    } finally {
      setSaving(false);
    }
  };

  const handleDownloadModel = async () => {
    setBusyAction("download");
    setError(null);
    setMessage(null);
    try {
      const res = await api.downloadEmbeddingModel();
      setEmbeddingStatus(res.status);
      setMessage(`Embedding model "${res.status.model_name}" is cached and ready.`);
      await loadAll();
      onDataChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Model download failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleReindexAll = async () => {
    setBusyAction("reindex");
    setError(null);
    setMessage(null);
    try {
      const res = await api.reindexAll();
      setMessage(
        `Reindexed ${res.reindexed_count} of ${res.total_documents} document(s) (${res.failed_count} failed).`,
      );
      await loadAll();
      onDataChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Reindex all failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleClearCache = async () => {
    setBusyAction("cache");
    setError(null);
    try {
      const res = await api.clearEmbeddingCache();
      setMessage(`Cleared ${res.cleared_entries} cached embedding vector(s).`);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clear embedding cache");
    } finally {
      setBusyAction(null);
    }
  };

  if (!settings) {
    return <div>{error ? <div className="alert alert-danger">{error}</div> : "Loading settings..."}</div>;
  }

  return (
    <form className="stack-md" onSubmit={handleSave}>
      <div className="page-header">
        <div>
          <h1 className="page-title">Settings</h1>
          <p className="page-subtitle">
            Configure CPU embeddings, local Ollama LLM, chunking, RRF retrieval, and privacy.
          </p>
        </div>
        <button type="submit" className="btn btn-primary" disabled={saving}>
          <Save size={15} />
          <span>{saving ? "Saving..." : "Save Settings"}</span>
        </button>
      </div>

      {error && <div className="alert alert-danger">{error}</div>}
      {message && <div className="alert alert-success">{message}</div>}

      {embeddingStatus && !embeddingStatus.compatible_with_index && (
        <div className="alert alert-warning">
          <div className="row-between" style={{ width: "100%" }}>
            <div>
              <strong>Index Re-embedding Required:</strong> {embeddingStatus.mismatch_reason}
            </div>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => void handleReindexAll()}
              disabled={busyAction !== null}
            >
              <RefreshCw size={14} />
              <span>Reindex All Now</span>
            </button>
          </div>
        </div>
      )}

      <div className="grid-2">
        <div className="card stack-sm">
          <h2 className="card-title">Embedding Configuration</h2>
          <label className="stack-sm">
            <span style={{ fontSize: 13, fontWeight: 600 }}>Embedding Provider</span>
            <select
              className="select"
              value={settings.embedding_provider}
              onChange={(e) =>
                setSettings({
                  ...settings,
                  embedding_provider: e.target.value as "fastembed" | "hash",
                })
              }
            >
              <option value="fastembed">fastembed (Local ONNX CPU)</option>
              <option value="hash">hash (Zero-Download Offline Fallback)</option>
            </select>
          </label>

          <label className="stack-sm">
            <span style={{ fontSize: 13, fontWeight: 600 }}>Embedding Model</span>
            <select
              className="select"
              value={settings.embedding_model}
              onChange={(e) => setSettings({ ...settings, embedding_model: e.target.value })}
            >
              {(embeddingStatus?.supported_models ?? []).map((m) => (
                <option key={m.model_name} value={m.model_name}>
                  {m.model_name} ({m.dimension}d, ~{m.size_mb_approx} MB
                  {m.multilingual ? ", multilingual" : ""})
                </option>
              ))}
            </select>
          </label>

          <label className="stack-sm">
            <span style={{ fontSize: 13, fontWeight: 600 }}>Batch Size</span>
            <input
              type="number"
              className="input"
              min={1}
              max={128}
              value={settings.embedding_batch_size}
              onChange={(e) =>
                setSettings({ ...settings, embedding_batch_size: Number(e.target.value) })
              }
            />
          </label>

          <label className="row-gap" style={{ fontSize: 13 }}>
            <input
              type="checkbox"
              checked={settings.embedding_auto_download}
              onChange={(e) =>
                setSettings({ ...settings, embedding_auto_download: e.target.checked })
              }
            />
            <span>Allow automatic model download on first use</span>
          </label>

          <div className="row-gap" style={{ marginTop: 6 }}>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => void handleDownloadModel()}
              disabled={busyAction !== null || settings.embedding_provider !== "fastembed"}
            >
              <Download size={14} />
              <span>{busyAction === "download" ? "Downloading..." : "Download Model"}</span>
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => void handleClearCache()}
              disabled={busyAction !== null}
            >
              <Trash2 size={14} />
              <span>Clear Cache</span>
            </button>
          </div>
        </div>

        <div className="card stack-sm">
          <div className="row-between">
            <h2 className="card-title" style={{ margin: 0 }}>
              LLM Configuration
            </h2>
            {llmStatus && <StatusBadge status={llmStatus.available ? "online" : "offline"} />}
          </div>

          <label className="stack-sm">
            <span style={{ fontSize: 13, fontWeight: 600 }}>LLM Provider</span>
            <select
              className="select"
              value={settings.llm_provider}
              onChange={(e) =>
                setSettings({
                  ...settings,
                  llm_provider: e.target.value as "ollama" | "mock" | "none",
                })
              }
            >
              <option value="ollama">ollama (Local Ollama Server)</option>
              <option value="none">none (Retrieval Only — No LLM)</option>
              <option value="mock">mock (Deterministic Grounded Test Provider)</option>
            </select>
          </label>

          <label className="stack-sm">
            <span style={{ fontSize: 13, fontWeight: 600 }}>Ollama Base URL</span>
            <input
              className="input"
              value={settings.ollama_base_url}
              onChange={(e) => setSettings({ ...settings, ollama_base_url: e.target.value })}
            />
          </label>

          <label className="stack-sm">
            <span style={{ fontSize: 13, fontWeight: 600 }}>Ollama Model Name</span>
            <input
              className="input"
              list="ollama-models-list"
              value={settings.ollama_model}
              onChange={(e) => setSettings({ ...settings, ollama_model: e.target.value })}
            />
            <datalist id="ollama-models-list">
              {installedOllamaModels.map((name) => (
                <option key={name} value={name} />
              ))}
            </datalist>
          </label>

          <div className="grid-2">
            <label className="stack-sm">
              <span style={{ fontSize: 13, fontWeight: 600 }}>Temperature</span>
              <input
                type="number"
                step="0.05"
                min={0}
                max={2}
                className="input"
                value={settings.llm_temperature}
                onChange={(e) =>
                  setSettings({ ...settings, llm_temperature: Number(e.target.value) })
                }
              />
            </label>
            <label className="stack-sm">
              <span style={{ fontSize: 13, fontWeight: 600 }}>Max Context Chars</span>
              <input
                type="number"
                min={1000}
                max={64000}
                className="input"
                value={settings.max_context_chars}
                onChange={(e) =>
                  setSettings({ ...settings, max_context_chars: Number(e.target.value) })
                }
              />
            </label>
          </div>

          <button type="button" className="btn btn-sm" onClick={() => void loadAll()}>
            <RefreshCw size={14} />
            <span>Verify Ollama Connection</span>
          </button>
        </div>
      </div>

      <div className="grid-2">
        <div className="card stack-sm">
          <h2 className="card-title">Chunking & Retrieval</h2>
          <div className="grid-2">
            <label className="stack-sm">
              <span style={{ fontSize: 13, fontWeight: 600 }}>Chunk Size (chars)</span>
              <input
                type="number"
                className="input"
                min={150}
                max={4000}
                value={settings.chunk_size}
                onChange={(e) => setSettings({ ...settings, chunk_size: Number(e.target.value) })}
              />
            </label>
            <label className="stack-sm">
              <span style={{ fontSize: 13, fontWeight: 600 }}>Chunk Overlap (chars)</span>
              <input
                type="number"
                className="input"
                min={0}
                max={1000}
                value={settings.chunk_overlap}
                onChange={(e) =>
                  setSettings({ ...settings, chunk_overlap: Number(e.target.value) })
                }
              />
            </label>
            <label className="stack-sm">
              <span style={{ fontSize: 13, fontWeight: 600 }}>RRF Constant (k)</span>
              <input
                type="number"
                className="input"
                min={1}
                max={500}
                value={settings.rrf_k}
                onChange={(e) => setSettings({ ...settings, rrf_k: Number(e.target.value) })}
              />
            </label>
            <label className="stack-sm">
              <span style={{ fontSize: 13, fontWeight: 600 }}>Default Top-K</span>
              <input
                type="number"
                className="input"
                min={1}
                max={50}
                value={settings.final_top_k}
                onChange={(e) => setSettings({ ...settings, final_top_k: Number(e.target.value) })}
              />
            </label>
          </div>

          <label className="row-gap" style={{ fontSize: 13 }}>
            <input
              type="checkbox"
              checked={settings.reranker_enabled}
              onChange={(e) => setSettings({ ...settings, reranker_enabled: e.target.checked })}
            />
            <span>Enable second-stage reranking by default</span>
          </label>
        </div>

        <div className="card stack-sm">
          <h2 className="card-title">
            <ShieldCheck size={16} /> Privacy & Storage
          </h2>
          <div className="row-between">
            <span>Host Binding</span>
            <span className="mono">{settings.host}</span>
          </div>
          <div className="row-between">
            <span>Telemetry / Analytics</span>
            <span className="badge badge-success">Disabled (Zero Telemetry)</span>
          </div>
          <label className="row-gap" style={{ fontSize: 13 }}>
            <input
              type="checkbox"
              checked={settings.log_content}
              onChange={(e) => setSettings({ ...settings, log_content: e.target.checked })}
            />
            <span>Allow logging document excerpts (keep unchecked for maximum privacy)</span>
          </label>

          {diagnostics && (
            <div style={{ marginTop: 6, fontSize: 12, color: "var(--text-muted)" }}>
              <div>
                <strong>Data Dir:</strong> <span className="mono">{diagnostics.storage.data_dir}</span>
              </div>
              <div>
                SQLite: {(diagnostics.storage.db_size_bytes / 1024).toFixed(1)} KB • Documents:{" "}
                {(diagnostics.storage.documents_size_bytes / 1024).toFixed(1)} KB • Vectors:{" "}
                {(diagnostics.storage.vectors_size_bytes / 1024).toFixed(1)} KB • Free Disk:{" "}
                {diagnostics.storage.disk_free_gb} GB
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="card stack-sm">
        <div className="row-between">
          <h2 className="card-title" style={{ margin: 0 }}>
            <HardDrive size={16} /> Index Management & System Diagnostics
          </h2>
          <button
            type="button"
            className="btn"
            onClick={() => void handleReindexAll()}
            disabled={busyAction !== null}
          >
            <RefreshCw size={14} />
            <span>{busyAction === "reindex" ? "Reindexing..." : "Reindex All Documents"}</span>
          </button>
        </div>

        {diagnostics && (
          <pre className="mono" style={{ margin: 0, overflowX: "auto", color: "var(--text-muted)" }}>
            {JSON.stringify(
              {
                app: diagnostics.app,
                database: diagnostics.database,
                vector_index: diagnostics.vector_index,
                privacy: diagnostics.privacy,
              },
              null,
              2,
            )}
          </pre>
        )}
      </div>
    </form>
  );
}
