// Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

import { useEffect, useState } from "react";
import { X } from "lucide-react";
import { api } from "../api/client";
import type { DocumentChunk, DocumentItem } from "../api/types";
import { StatusBadge } from "./StatusBadge";

interface DocumentPreviewModalProps {
  documentId: string | null;
  onClose: () => void;
}

export function DocumentPreviewModal({ documentId, onClose }: DocumentPreviewModalProps) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [doc, setDoc] = useState<DocumentItem | null>(null);
  const [chunks, setChunks] = useState<DocumentChunk[]>([]);
  const [truncated, setTruncated] = useState(false);

  useEffect(() => {
    if (!documentId) return;
    let active = true;
    setLoading(true);
    setError(null);
    api
      .previewDocument(documentId)
      .then((res) => {
        if (!active) return;
        setDoc(res.document);
        setChunks(res.chunks);
        setTruncated(res.truncated);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to load preview");
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      active = false;
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [documentId, onClose]);

  if (!documentId) return null;

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Document preview"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-panel">
        <div className="modal-header">
          <div>
            <div style={{ fontWeight: 700, fontSize: 16 }}>
              {doc ? doc.filename : "Document Preview"}
            </div>
            {doc && (
              <div className="row-gap" style={{ marginTop: 4, fontSize: 12, color: "var(--text-muted)" }}>
                <StatusBadge status={doc.status} />
                <span>{doc.file_type.toUpperCase()}</span>
                <span>{doc.chunk_count} chunks</span>
                {doc.page_count !== null && <span>{doc.page_count} pages</span>}
                {doc.slide_count !== null && <span>{doc.slide_count} slides</span>}
                {doc.sheet_count !== null && <span>{doc.sheet_count} sheets</span>}
              </div>
            )}
          </div>
          <button type="button" className="btn btn-sm" onClick={onClose} aria-label="Close preview">
            <X size={16} />
          </button>
        </div>

        <div className="modal-body">
          {loading && <div>Loading extracted chunks...</div>}
          {error && <div className="alert alert-danger">{error}</div>}
          {doc?.error_message && (
            <div className="alert alert-danger">
              <strong>Extraction Error:</strong> {doc.error_message}
            </div>
          )}
          {!loading && !error && chunks.length === 0 && (
            <div style={{ color: "var(--text-muted)" }}>No indexed chunks available for preview.</div>
          )}
          {chunks.map((chunk) => (
            <div
              key={chunk.id}
              style={{
                border: "1px solid var(--border)",
                borderRadius: "var(--radius-sm)",
                padding: 12,
              }}
            >
              <div className="row-between" style={{ marginBottom: 6 }}>
                <span className="badge badge-info">{chunk.source_location}</span>
                <span className="mono" style={{ color: "var(--text-muted)" }}>
                  #{chunk.chunk_position} • {chunk.char_count} chars
                </span>
              </div>
              {chunk.section_heading && (
                <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 4, color: "var(--text-muted)" }}>
                  {chunk.section_heading}
                </div>
              )}
              <div style={{ whiteSpace: "pre-wrap", fontSize: 13 }}>{chunk.text}</div>
            </div>
          ))}
          {truncated && (
            <div style={{ fontSize: 12, color: "var(--text-muted)", textAlign: "center" }}>
              Showing first {chunks.length} chunks.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
