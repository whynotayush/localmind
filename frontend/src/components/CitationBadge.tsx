// Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

import { useState } from "react";
import { ChevronDown, ChevronUp, FileText } from "lucide-react";
import type { VerifiedCitation } from "../api/types";

interface CitationListProps {
  citations: VerifiedCitation[];
  onPreviewDocument: (documentId: string) => void;
}

export function CitationList({ citations, onPreviewDocument }: CitationListProps) {
  const [expandedId, setExpandedId] = useState<number | null>(null);

  if (citations.length === 0) return null;

  return (
    <div className="stack-sm" style={{ marginTop: 12 }}>
      <div style={{ fontSize: 12, fontWeight: 700, color: "var(--text-muted)" }}>
        Verified Sources ({citations.length})
      </div>
      {citations.map((c) => {
        const isOpen = expandedId === c.citation_id;
        return (
          <div key={`${c.citation_id}-${c.chunk_id}`} className="citation-card">
            <div className="row-between">
              <button
                type="button"
                className="btn btn-sm"
                style={{ border: "none", background: "transparent", padding: 0 }}
                onClick={() => setExpandedId(isOpen ? null : c.citation_id)}
                aria-expanded={isOpen}
              >
                <span className="citation-chip">[{c.citation_id}]</span>
                <FileText size={14} aria-hidden="true" />
                <span style={{ fontWeight: 600, fontSize: 13 }}>{c.display_label}</span>
                {isOpen ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
              </button>

              <button
                type="button"
                className="btn btn-sm"
                onClick={() => onPreviewDocument(c.document_id)}
              >
                Preview Source
              </button>
            </div>

            {isOpen && (
              <div
                style={{
                  marginTop: 8,
                  paddingTop: 8,
                  borderTop: "1px solid var(--border)",
                  fontSize: 13,
                  color: "var(--text-muted)",
                }}
              >
                {c.section_heading && (
                  <div style={{ marginBottom: 4 }}>
                    <strong>Section:</strong> {c.section_heading}
                  </div>
                )}
                <div style={{ color: "var(--text)" }}>{c.excerpt}</div>
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
