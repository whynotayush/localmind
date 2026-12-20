// Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import type { StatsResponse } from "../api/types";

const MOCK_STATS: StatsResponse = {
  counts: {
    total_documents: 3,
    indexed_documents: 3,
    failed_documents: 0,
    total_bytes: 12288,
    total_collections: 1,
    total_chunks: 14,
    total_conversations: 1,
    fts5_available: true,
  },
  vector_index: { count: 14, dimension: 384 },
  embedding: {
    provider: "hash",
    model_name: "hash-384",
    dimension: 384,
    loaded: true,
    available_locally: true,
    auto_download: false,
    compatible_with_index: true,
    mismatch_reason: null,
    indexed_metadata: null,
    supported_models: [
      {
        model_name: "BAAI/bge-small-en-v1.5",
        dimension: 384,
        size_mb_approx: 67,
        multilingual: false,
        description: "Recommended CPU model",
      },
    ],
  },
  llm: {
    provider: "mock",
    base_url: "local://mock",
    available: true,
    selected_model: "localmind-mock-grounded",
    selected_model_installed: true,
    installed_models: ["localmind-mock-grounded"],
    error: null,
  },
  recent_jobs: [],
  collections: [
    {
      id: "default",
      name: "General",
      description: "Default local knowledge collection",
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
      document_count: 3,
      chunk_count: 14,
    },
  ],
};

describe("LocalMind App", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/api/stats")) {
        return new Response(JSON.stringify(MOCK_STATS), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/collections")) {
        return new Response(JSON.stringify({ collections: MOCK_STATS.collections }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/documents")) {
        return new Response(
          JSON.stringify({
            documents: [
              {
                id: "d1",
                collection_id: "default",
                filename: "vector_notes.pdf",
                normalized_filename: "vector_notes.pdf",
                file_type: "pdf",
                file_size_bytes: 4096,
                sha256: "abcdef1234567890",
                storage_path: "/tmp/vector_notes.pdf",
                status: "indexed",
                error_message: null,
                page_count: 4,
                slide_count: null,
                sheet_count: null,
                chunk_count: 6,
                metadata: {},
                created_at: "2026-01-01T00:00:00Z",
                updated_at: "2026-01-01T00:00:00Z",
                indexed_at: "2026-01-01T00:00:00Z",
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/search")) {
        return new Response(
          JSON.stringify({
            mode: "hybrid",
            query: "cosine",
            results: [
              {
                rank: 1,
                score: 0.032,
                chunk_id: "c1",
                document_id: "d1",
                collection_id: "default",
                filename: "vector_notes.pdf",
                file_type: "pdf",
                source_location: "Page 2",
                display_label: "vector_notes.pdf — Page 2",
                page_number: 2,
                slide_number: null,
                sheet_name: null,
                section_heading: "Cosine",
                chunk_position: 0,
                excerpt: "Exact cosine similarity runs in NumPy.",
                text: "Exact cosine similarity runs in NumPy.",
                semantic_rank: 1,
                semantic_score: 0.91,
                keyword_rank: 1,
                keyword_score: 3.4,
                rrf_score: 0.032,
                rerank_score: null,
              },
            ],
            diagnostics: { total_latency_ms: 1.5 },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/chat/conversations")) {
        return new Response(JSON.stringify({ conversations: [] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/settings")) {
        return new Response(
          JSON.stringify({
            settings: {
              host: "127.0.0.1",
              port: 8000,
              data_dir: "/home/user/.localmind",
              max_upload_size_mb: 50,
              chunk_size: 750,
              chunk_overlap: 120,
              min_chunk_chars: 40,
              embedding_provider: "hash",
              embedding_model: "BAAI/bge-small-en-v1.5",
              embedding_auto_download: false,
              embedding_batch_size: 16,
              semantic_candidates: 20,
              keyword_candidates: 20,
              rrf_k: 60,
              final_top_k: 6,
              reranker_enabled: false,
              reranker_provider: "lexical",
              llm_provider: "mock",
              ollama_base_url: "http://127.0.0.1:11434",
              ollama_model: "llama3.2:3b",
              llm_temperature: 0.1,
              llm_timeout_seconds: 120,
              max_context_chars: 12000,
              log_content: false,
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/api/models/embedding")) {
        return new Response(JSON.stringify(MOCK_STATS.embedding), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/models/llm")) {
        return new Response(JSON.stringify({ connection: MOCK_STATS.llm, models: [] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/api/diagnostics")) {
        return new Response(
          JSON.stringify({
            app: { version: "0.1.0", python_version: "3.12", platform: "Linux", pid: 1, process_rss_mb: 42 },
            privacy: {
              localhost_only_default: true,
              host_binding: "127.0.0.1",
              log_content: false,
              telemetry_enabled: false,
              auto_download_models: false,
            },
            storage: {
              data_dir: "/home/user/.localmind",
              db_size_bytes: 4096,
              documents_size_bytes: 4096,
              vectors_size_bytes: 2048,
              cache_size_bytes: 0,
              disk_free_gb: 20,
            },
            database: {
              sqlite_version: "3.46.0",
              fts5_available: true,
              schema_version: 1,
              recovered_interrupted_jobs: 0,
            },
            vector_index: { count: 14, dimension: 384, scan_block_size: 4096 },
            embedding: MOCK_STATS.embedding,
            llm: MOCK_STATS.llm,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({}), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });
  });

  it("navigates across Dashboard, Knowledge Library, Search, Ask AI, and Settings", async () => {
    const user = userEvent.setup();
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText("Indexed Documents")).toBeInTheDocument();
      expect(screen.getByText("14")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /Knowledge Library/i }));
    await waitFor(() => {
      expect(screen.getByText("vector_notes.pdf")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /^Search$/i }));
    const queryBox = screen.getByLabelText("Search query");
    await user.type(queryBox, "cosine");
    const searchButtons = screen.getAllByRole("button", { name: /^Search$/i });
    await user.click(searchButtons[searchButtons.length - 1]);

    await waitFor(() => {
      expect(screen.getByText("vector_notes.pdf — Page 2")).toBeInTheDocument();
      expect(screen.getByText("Exact cosine similarity runs in NumPy.")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /Ask AI/i }));
    await waitFor(() => {
      expect(screen.getByLabelText("Question input")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /Settings/i }));
    await waitFor(() => {
      expect(screen.getByText("Disabled (Zero Telemetry)")).toBeInTheDocument();
    });
  });
});
