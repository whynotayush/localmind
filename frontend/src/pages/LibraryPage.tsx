// Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Eye,
  FolderInput,
  FolderPlus,
  RefreshCw,
  Trash2,
  UploadCloud,
} from "lucide-react";
import { api } from "../api/client";
import type { CollectionItem, DocumentItem, UploadFileResult } from "../api/types";
import { StatusBadge } from "../components/StatusBadge";

interface LibraryPageProps {
  onPreviewDocument: (documentId: string) => void;
  onDataChanged: () => void;
}

const FILE_TYPE_FILTERS = [
  { id: "", label: "All Types" },
  { id: "pdf", label: "PDF" },
  { id: "docx", label: "DOCX" },
  { id: "markdown", label: "Markdown" },
  { id: "txt", label: "TXT" },
  { id: "html", label: "HTML" },
  { id: "csv", label: "CSV" },
  { id: "xlsx", label: "XLSX" },
  { id: "pptx", label: "PPTX" },
  { id: "json", label: "JSON" },
];

export function LibraryPage({ onPreviewDocument, onDataChanged }: LibraryPageProps) {
  const [collections, setCollections] = useState<CollectionItem[]>([]);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedCollection, setSelectedCollection] = useState<string>("default");
  const [filterCollection, setFilterCollection] = useState<string>("");
  const [fileTypeFilter, setFileTypeFilter] = useState<string>("");
  const [searchTerm, setSearchTerm] = useState<string>("");
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadOutcomes, setUploadOutcomes] = useState<UploadFileResult[]>([]);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [newCollectionName, setNewCollectionName] = useState("");
  const [newCollectionDesc, setNewCollectionDesc] = useState("");
  const [showNewCollection, setShowNewCollection] = useState(false);

  const [importDirPath, setImportDirPath] = useState("");
  const [showImportDir, setShowImportDir] = useState(false);

  const [pendingDeleteId, setPendingDeleteId] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadData = useCallback(async () => {
    setError(null);
    try {
      const [colls, docs] = await Promise.all([
        api.listCollections(),
        api.listDocuments({
          collection_id: filterCollection || undefined,
          file_type: fileTypeFilter || undefined,
          search: searchTerm || undefined,
        }),
      ]);
      setCollections(colls);
      setDocuments(docs);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load knowledge library");
    }
  }, [filterCollection, fileTypeFilter, searchTerm]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const handleFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList);
    if (files.length === 0) return;
    setUploading(true);
    setError(null);
    setStatusMessage(null);
    try {
      const outcomes = await api.uploadDocuments(files, selectedCollection, false);
      setUploadOutcomes(outcomes);
      await loadData();
      onDataChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  };

  const handleCreateCollection = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newCollectionName.trim()) return;
    setError(null);
    try {
      const created = await api.createCollection(newCollectionName, newCollectionDesc);
      setNewCollectionName("");
      setNewCollectionDesc("");
      setShowNewCollection(false);
      setSelectedCollection(created.id);
      setStatusMessage(`Created collection "${created.name}".`);
      await loadData();
      onDataChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create collection");
    }
  };

  const handleImportDirectory = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!importDirPath.trim()) return;
    setUploading(true);
    setError(null);
    try {
      const res = await api.importDirectory(importDirPath.trim(), selectedCollection, true);
      setStatusMessage(
        `Directory import: ${res.imported_count} indexed, ${res.duplicate_count} duplicate(s), ${res.failed_count} failed, ${res.skipped_count} skipped.`,
      );
      setShowImportDir(false);
      setImportDirPath("");
      await loadData();
      onDataChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Directory import failed");
    } finally {
      setUploading(false);
    }
  };

  const handleReindex = async (docId: string) => {
    setError(null);
    setStatusMessage(null);
    try {
      const res = await api.reindexDocument(docId);
      setStatusMessage(`Reindexed "${res.document.filename}" (${res.chunks_created} chunks).`);
      await loadData();
      onDataChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Reindex failed");
    }
  };

  const handleDelete = async (docId: string) => {
    setError(null);
    try {
      await api.deleteDocument(docId);
      setPendingDeleteId(null);
      setStatusMessage("Document deleted from database, FTS5 keyword index, and vector store.");
      await loadData();
      onDataChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed");
    }
  };

  return (
    <div className="stack-md">
      <div className="page-header">
        <div>
          <h1 className="page-title">Knowledge Library</h1>
          <p className="page-subtitle">
            Upload, organize, preview, reindex, or delete local documents across all supported
            formats.
          </p>
        </div>
        <div className="row-gap">
          <button
            type="button"
            className="btn"
            onClick={() => setShowNewCollection((v) => !v)}
          >
            <FolderPlus size={15} />
            <span>New Collection</span>
          </button>
          <button type="button" className="btn" onClick={() => setShowImportDir((v) => !v)}>
            <FolderInput size={15} />
            <span>Import Directory</span>
          </button>
        </div>
      </div>

      {error && <div className="alert alert-danger">{error}</div>}
      {statusMessage && <div className="alert alert-success">{statusMessage}</div>}

      {showNewCollection && (
        <form className="card stack-sm" onSubmit={handleCreateCollection}>
          <div style={{ fontWeight: 600 }}>Create Collection</div>
          <div className="grid-2">
            <input
              className="input"
              placeholder="Collection name (e.g., Research Papers)"
              value={newCollectionName}
              onChange={(e) => setNewCollectionName(e.target.value)}
              required
            />
            <input
              className="input"
              placeholder="Optional description"
              value={newCollectionDesc}
              onChange={(e) => setNewCollectionDesc(e.target.value)}
            />
          </div>
          <div className="row-gap">
            <button type="submit" className="btn btn-primary">
              Create Collection
            </button>
            <button type="button" className="btn" onClick={() => setShowNewCollection(false)}>
              Cancel
            </button>
          </div>
        </form>
      )}

      {showImportDir && (
        <form className="card stack-sm" onSubmit={handleImportDirectory}>
          <div style={{ fontWeight: 600 }}>Import Local Directory into Target Collection</div>
          <input
            className="input"
            placeholder="Absolute directory path (e.g., C:\\Users\\you\\Documents\\Notes)"
            value={importDirPath}
            onChange={(e) => setImportDirPath(e.target.value)}
            required
          />
          <div className="row-gap">
            <button type="submit" className="btn btn-primary" disabled={uploading}>
              Start Directory Import
            </button>
            <button type="button" className="btn" onClick={() => setShowImportDir(false)}>
              Cancel
            </button>
          </div>
        </form>
      )}

      <div className="card stack-sm">
        <div className="row-between">
          <div style={{ fontWeight: 600 }}>Upload Documents</div>
          <label className="row-gap" style={{ fontSize: 13 }}>
            <span>Target Collection:</span>
            <select
              className="select"
              style={{ width: "auto" }}
              value={selectedCollection}
              onChange={(e) => setSelectedCollection(e.target.value)}
              aria-label="Target collection for upload"
            >
              {collections.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div
          className={`dropzone${dragging ? " dragging" : ""}`}
          role="button"
          tabIndex={0}
          aria-label="Upload documents by clicking or dragging files here"
          onClick={() => fileInputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            if (e.dataTransfer.files.length > 0) {
              void handleFiles(e.dataTransfer.files);
            }
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".pdf,.docx,.txt,.md,.markdown,.html,.htm,.csv,.xlsx,.pptx,.json"
            style={{ display: "none" }}
            onChange={(e) => {
              if (e.target.files) void handleFiles(e.target.files);
              e.target.value = "";
            }}
          />
          <UploadCloud size={28} style={{ color: "var(--accent)", marginBottom: 8 }} />
          <div style={{ fontWeight: 600 }}>
            {uploading ? "Processing & indexing documents..." : "Drop files here or click to browse"}
          </div>
          <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 4 }}>
            Supports PDF, DOCX, TXT, Markdown, HTML, CSV, XLSX, PPTX, and JSON
          </div>
        </div>

        {uploadOutcomes.length > 0 && (
          <div className="stack-sm">
            {uploadOutcomes.map((item, idx) => (
              <div
                key={`${item.filename}-${idx}`}
                className={`alert ${
                  item.status === "failed"
                    ? "alert-danger"
                    : item.duplicate
                      ? "alert-warning"
                      : "alert-success"
                }`}
              >
                <div style={{ flex: 1 }}>
                  <strong>{item.filename}</strong> —{" "}
                  {item.duplicate
                    ? "Duplicate skipped (identical SHA-256 already in collection)."
                    : item.status === "failed"
                      ? item.error || "Extraction failed"
                      : `Indexed successfully (${item.chunks_created ?? 0} chunks).`}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="card stack-sm">
        <div className="row-between">
          <div className="row-gap" style={{ flex: 1, minWidth: 240 }}>
            <input
              className="input"
              placeholder="Filter documents by filename..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              aria-label="Filter documents by filename"
            />
          </div>
          <select
            className="select"
            style={{ width: "auto" }}
            value={filterCollection}
            onChange={(e) => setFilterCollection(e.target.value)}
            aria-label="Filter by collection"
          >
            <option value="">All Collections</option>
            {collections.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name} ({c.document_count})
              </option>
            ))}
          </select>
        </div>

        <div className="chip-row" role="group" aria-label="Filter by file type">
          {FILE_TYPE_FILTERS.map((ft) => (
            <button
              key={ft.id || "all"}
              type="button"
              className={`chip${fileTypeFilter === ft.id ? " active" : ""}`}
              onClick={() => setFileTypeFilter(ft.id)}
            >
              {ft.label}
            </button>
          ))}
        </div>
      </div>

      <div className="stack-sm">
        {documents.length === 0 ? (
          <div className="card" style={{ color: "var(--text-muted)", textAlign: "center", padding: 32 }}>
            No documents match the current filters.
          </div>
        ) : (
          documents.map((doc) => (
            <div key={doc.id} className="card">
              <div className="row-between">
                <div style={{ minWidth: 0, flex: 1 }}>
                  <div className="row-gap">
                    <strong style={{ fontSize: 15 }}>{doc.filename}</strong>
                    <StatusBadge status={doc.status} />
                    <span className="badge badge-neutral">{doc.file_type.toUpperCase()}</span>
                  </div>
                  <div
                    className="row-gap"
                    style={{ marginTop: 6, fontSize: 12, color: "var(--text-muted)" }}
                  >
                    <span>{(doc.file_size_bytes / 1024).toFixed(1)} KB</span>
                    <span>•</span>
                    <span>{doc.chunk_count} chunks</span>
                    {doc.page_count !== null && <span>• {doc.page_count} pages</span>}
                    {doc.slide_count !== null && <span>• {doc.slide_count} slides</span>}
                    {doc.sheet_count !== null && <span>• {doc.sheet_count} sheets</span>}
                    <span>•</span>
                    <span className="mono">sha256:{doc.sha256.slice(0, 12)}</span>
                  </div>
                  {doc.error_message && (
                    <div style={{ marginTop: 8, fontSize: 12, color: "var(--danger)" }}>
                      {doc.error_message}
                    </div>
                  )}
                </div>

                <div className="row-gap">
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => onPreviewDocument(doc.id)}
                  >
                    <Eye size={14} />
                    <span>Preview</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => void handleReindex(doc.id)}
                  >
                    <RefreshCw size={14} />
                    <span>Reindex</span>
                  </button>

                  {pendingDeleteId === doc.id ? (
                    <div className="row-gap">
                      <button
                        type="button"
                        className="btn btn-sm btn-danger"
                        onClick={() => void handleDelete(doc.id)}
                      >
                        Confirm Delete
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => setPendingDeleteId(null)}
                      >
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-sm btn-danger"
                      onClick={() => setPendingDeleteId(doc.id)}
                    >
                      <Trash2 size={14} />
                      <span>Delete</span>
                    </button>
                  )}
                </div>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
