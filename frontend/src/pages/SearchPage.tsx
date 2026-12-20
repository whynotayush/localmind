// Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

import { useEffect, useState } from "react";
import { Eye, Search as SearchIcon } from "lucide-react";
import { api } from "../api/client";
import type { CollectionItem, SearchMode, SearchResponse } from "../api/types";

interface SearchPageProps {
  onPreviewDocument: (documentId: string) => void;
}

export function SearchPage({ onPreviewDocument }: SearchPageProps) {
  const [collections, setCollections] = useState<CollectionItem[]>([]);
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<SearchMode>("hybrid");
  const [topK, setTopK] = useState(6);
  const [collectionId, setCollectionId] = useState("");
  const [fileType, setFileType] = useState("");
  const [useReranker, setUseReranker] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<SearchResponse | null>(null);

  useEffect(() => {
    void api
      .listCollections()
      .then(setCollections)
      .catch(() => {});
  }, []);

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.search({
        query: query.trim(),
        mode,
        top_k: topK,
        collection_id: collectionId || null,
        file_types: fileType ? [fileType] : null,
        use_reranker: useReranker,
      });
      setResponse(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Search failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="stack-md">
      <div className="page-header">
        <div>
          <h1 className="page-title">Search</h1>
          <p className="page-subtitle">
            Compare exact keyword BM25, NumPy cosine semantic search, and RRF hybrid retrieval.
          </p>
        </div>
      </div>

      {error && <div className="alert alert-danger">{error}</div>}

      <form className="card stack-sm" onSubmit={handleSearch}>
        <div className="row-gap">
          <input
            className="input"
            style={{ flex: 1 }}
            placeholder='Search keywords, "exact phrases", identifiers, or natural language...'
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            aria-label="Search query"
          />
          <button type="submit" className="btn btn-primary" disabled={loading || !query.trim()}>
            <SearchIcon size={15} />
            <span>{loading ? "Searching..." : "Search"}</span>
          </button>
        </div>

        <div className="row-between">
          <div className="chip-row" role="group" aria-label="Search mode">
            {(["hybrid", "semantic", "keyword"] as SearchMode[]).map((m) => (
              <button
                key={m}
                type="button"
                className={`chip${mode === m ? " active" : ""}`}
                onClick={() => setMode(m)}
              >
                {m === "hybrid"
                  ? "Hybrid (RRF)"
                  : m === "semantic"
                    ? "Semantic (Vector)"
                    : "Keyword (BM25)"}
              </button>
            ))}
          </div>

          <div className="row-gap">
            <select
              className="select"
              style={{ width: "auto" }}
              value={collectionId}
              onChange={(e) => setCollectionId(e.target.value)}
              aria-label="Collection filter"
            >
              <option value="">All Collections</option>
              {collections.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </select>

            <select
              className="select"
              style={{ width: "auto" }}
              value={fileType}
              onChange={(e) => setFileType(e.target.value)}
              aria-label="File type filter"
            >
              <option value="">All Types</option>
              <option value="pdf">PDF</option>
              <option value="docx">DOCX</option>
              <option value="markdown">Markdown</option>
              <option value="txt">TXT</option>
              <option value="html">HTML</option>
              <option value="csv">CSV</option>
              <option value="xlsx">XLSX</option>
              <option value="pptx">PPTX</option>
              <option value="json">JSON</option>
            </select>

            <select
              className="select"
              style={{ width: "auto" }}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              aria-label="Result limit"
            >
              <option value={3}>Top 3</option>
              <option value={6}>Top 6</option>
              <option value={10}>Top 10</option>
              <option value={20}>Top 20</option>
            </select>

            <label className="row-gap" style={{ fontSize: 13 }}>
              <input
                type="checkbox"
                checked={useReranker}
                onChange={(e) => setUseReranker(e.target.checked)}
              />
              <span>Rerank</span>
            </label>
          </div>
        </div>
      </form>

      {response && (
        <div className="stack-md">
          <div className="card">
            <div className="row-between" style={{ marginBottom: 6 }}>
              <strong>
                {response.results.length} Result(s) — {response.mode.toUpperCase()}
              </strong>
              <span className="mono" style={{ color: "var(--text-muted)" }}>
                Latency: {String(response.diagnostics.total_latency_ms ?? 0)} ms
              </span>
            </div>
            <pre className="mono" style={{ margin: 0, overflowX: "auto", color: "var(--text-muted)" }}>
              {JSON.stringify(response.diagnostics, null, 2)}
            </pre>
          </div>

          {response.results.length === 0 ? (
            <div className="card" style={{ textAlign: "center", color: "var(--text-muted)", padding: 28 }}>
              No matching passages found.
            </div>
          ) : (
            response.results.map((hit) => (
              <div key={hit.chunk_id} className="card stack-sm">
                <div className="row-between">
                  <div className="row-gap">
                    <span className="badge badge-info">#{hit.rank}</span>
                    <strong>{hit.display_label}</strong>
                    {hit.section_heading && (
                      <span className="badge badge-neutral">{hit.section_heading}</span>
                    )}
                  </div>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => onPreviewDocument(hit.document_id)}
                  >
                    <Eye size={14} />
                    <span>Preview Document</span>
                  </button>
                </div>

                <div style={{ whiteSpace: "pre-wrap", fontSize: 14 }}>{hit.text}</div>

                <div className="row-gap mono" style={{ color: "var(--text-muted)" }}>
                  <span>score={hit.score.toFixed(4)}</span>
                  {hit.semantic_rank !== null && (
                    <span>
                      • vec=#{hit.semantic_rank} ({hit.semantic_score?.toFixed(4)})
                    </span>
                  )}
                  {hit.keyword_rank !== null && (
                    <span>
                      • bm25=#{hit.keyword_rank} ({hit.keyword_score?.toFixed(4)})
                    </span>
                  )}
                  {hit.rrf_score !== null && <span>• rrf={hit.rrf_score.toFixed(5)}</span>}
                  {hit.rerank_score !== null && (
                    <span>• rerank={hit.rerank_score.toFixed(4)}</span>
                  )}
                </div>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
}
