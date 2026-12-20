// Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";

function createSseStream(events: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream({
    start(controller) {
      for (const frame of events) {
        controller.enqueue(encoder.encode(frame));
      }
      controller.close();
    },
  });
}

describe("LocalMind Interactive Workflows", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    Object.assign(navigator, {
      clipboard: { writeText: vi.fn().mockResolvedValue(undefined) },
    });
  });

  it("supports Ask AI SSE streaming, citation expansion, Library delete confirmation, and Settings save", async () => {
    let savedRrf = 60;
    const docs = [
      {
        id: "doc-1",
        collection_id: "default",
        filename: "physics.pdf",
        normalized_filename: "physics.pdf",
        file_type: "pdf",
        file_size_bytes: 2048,
        sha256: "deadbeef12345678",
        storage_path: "/tmp/physics.pdf",
        status: "indexed",
        error_message: null,
        page_count: 12,
        slide_count: null,
        sheet_count: null,
        chunk_count: 5,
        metadata: {},
        created_at: "2026-01-01T00:00:00Z",
        updated_at: "2026-01-01T00:00:00Z",
        indexed_at: "2026-01-01T00:00:00Z",
      },
    ];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      const method = init?.method ?? "GET";

      if (url.includes("/api/stats")) {
        return new Response(
          JSON.stringify({
            counts: {
              total_documents: docs.length,
              indexed_documents: docs.length,
              failed_documents: 0,
              total_bytes: 2048,
              total_collections: 1,
              total_chunks: 5,
              total_conversations: 1,
              fts5_available: true,
            },
            vector_index: { count: 5, dimension: 384 },
            embedding: {
              provider: "fastembed",
              model_name: "BAAI/bge-small-en-v1.5",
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
              provider: "ollama",
              base_url: "http://127.0.0.1:11434",
              available: true,
              selected_model: "llama3.2:3b",
              selected_model_installed: true,
              installed_models: ["llama3.2:3b"],
              error: null,
            },
            recent_jobs: [],
            collections: [
              {
                id: "default",
                name: "General",
                description: "Default",
                created_at: "2026-01-01T00:00:00Z",
                updated_at: "2026-01-01T00:00:00Z",
                document_count: docs.length,
                chunk_count: 5,
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }

      if (url.includes("/api/collections")) {
        return new Response(
          JSON.stringify({
            collections: [
              {
                id: "default",
                name: "General",
                description: "Default",
                created_at: "2026-01-01T00:00:00Z",
                updated_at: "2026-01-01T00:00:00Z",
                document_count: docs.length,
                chunk_count: 5,
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }

      if (url.includes("/api/documents/doc-1/preview")) {
        return new Response(
          JSON.stringify({
            document: docs[0],
            chunks: [
              {
                id: "ck-1",
                document_id: "doc-1",
                collection_id: "default",
                filename: "physics.pdf",
                source_location: "Page 12",
                page_number: 12,
                slide_number: null,
                sheet_name: null,
                section_heading: "Momentum",
                chunk_position: 0,
                text: "Momentum p equals mass times velocity.",
                content_hash: "h1",
                char_count: 38,
                created_at: "2026-01-01T00:00:00Z",
              },
            ],
            truncated: false,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }

      if (url.endsWith("/api/documents/doc-1") && method === "DELETE") {
        docs.splice(0, 1);
        return new Response(
          JSON.stringify({ deleted_document_id: "doc-1", vectors_removed: 5 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }

      if (url.includes("/api/documents")) {
        return new Response(JSON.stringify({ documents: [...docs] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }

      if (url.includes("/api/chat/conversations")) {
        return new Response(JSON.stringify({ conversations: [] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }

      if (url.includes("/api/chat/stream") && method === "POST") {
        const stream = createSseStream([
          `event: meta\ndata: ${JSON.stringify({ conversation_id: "conv-1", retrieval: {} })}\n\n`,
          `event: token\ndata: ${JSON.stringify({ token: "Momentum p = mv [1]." })}\n\n`,
          `event: done\ndata: ${JSON.stringify({
            conversation_id: "conv-1",
            message_id: "msg-1",
            answer: "Momentum p = mv [1].",
            citations: [
              {
                citation_id: 1,
                document_id: "doc-1",
                collection_id: "default",
                chunk_id: "ck-1",
                filename: "physics.pdf",
                source_location: "Page 12",
                page_number: 12,
                slide_number: null,
                sheet_name: null,
                section_heading: "Momentum",
                excerpt: "Momentum p equals mass times velocity.",
                display_label: "physics.pdf — Page 12",
                score: 0.92,
              },
            ],
            insufficient_evidence: false,
            diagnostics: { retrieved_count: 1 },
          })}\n\n`,
        ]);
        return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
      }

      if (url.includes("/api/settings") && method === "PATCH") {
        const body = JSON.parse(String(init?.body ?? "{}"));
        savedRrf = body.rrf_k ?? savedRrf;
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
              embedding_provider: "fastembed",
              embedding_model: "BAAI/bge-small-en-v1.5",
              embedding_auto_download: false,
              embedding_batch_size: 16,
              semantic_candidates: 20,
              keyword_candidates: 20,
              rrf_k: savedRrf,
              final_top_k: 6,
              reranker_enabled: false,
              reranker_provider: "lexical",
              llm_provider: "ollama",
              ollama_base_url: "http://127.0.0.1:11434",
              ollama_model: "llama3.2:3b",
              llm_temperature: 0.1,
              llm_timeout_seconds: 120,
              max_context_chars: 12000,
              log_content: false,
            },
            embedding: {
              provider: "fastembed",
              model_name: "BAAI/bge-small-en-v1.5",
              dimension: 384,
              loaded: true,
              available_locally: true,
              auto_download: false,
              compatible_with_index: true,
              mismatch_reason: null,
              indexed_metadata: null,
              supported_models: [],
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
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
              embedding_provider: "fastembed",
              embedding_model: "BAAI/bge-small-en-v1.5",
              embedding_auto_download: false,
              embedding_batch_size: 16,
              semantic_candidates: 20,
              keyword_candidates: 20,
              rrf_k: savedRrf,
              final_top_k: 6,
              reranker_enabled: false,
              reranker_provider: "lexical",
              llm_provider: "ollama",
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
        return new Response(
          JSON.stringify({
            provider: "fastembed",
            model_name: "BAAI/bge-small-en-v1.5",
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
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }

      if (url.includes("/api/models/llm")) {
        return new Response(
          JSON.stringify({
            connection: {
              provider: "ollama",
              base_url: "http://127.0.0.1:11434",
              available: true,
              selected_model: "llama3.2:3b",
              selected_model_installed: true,
              installed_models: ["llama3.2:3b"],
              error: null,
            },
            models: [{ name: "llama3.2:3b", parameter_size: "3B" }],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }

      if (url.includes("/api/diagnostics")) {
        return new Response(
          JSON.stringify({
            app: { version: "0.1.0", python_version: "3.12", platform: "Linux", pid: 1, process_rss_mb: 55 },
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
              documents_size_bytes: 2048,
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
            vector_index: { count: 5, dimension: 384, scan_block_size: 4096 },
            embedding: {},
            llm: {},
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }

      return new Response(JSON.stringify({}), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const user = userEvent.setup();
    render(<App />);

    // Ask AI streaming + citation expansion + preview modal
    await user.click(screen.getByRole("button", { name: /Ask AI/i }));
    await user.type(screen.getByLabelText("Question input"), "What is momentum?");
    await user.click(screen.getByRole("button", { name: /^Ask$/i }));

    await waitFor(() => {
      expect(screen.getByText("Momentum p = mv [1].")).toBeInTheDocument();
      expect(screen.getByText("physics.pdf — Page 12")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /physics\.pdf — Page 12/i }));
    expect(screen.getByText("Momentum p equals mass times velocity.")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Preview Source/i }));
    await waitFor(() => {
      expect(screen.getByRole("dialog", { name: "Document preview" })).toBeInTheDocument();
    });
    await user.click(screen.getByRole("button", { name: "Close preview" }));

    // Library delete confirmation
    await user.click(screen.getByRole("button", { name: /Knowledge Library/i }));
    await waitFor(() => expect(screen.getByText("physics.pdf")).toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: /Delete/i }));
    await user.click(screen.getByRole("button", { name: /Confirm Delete/i }));
    await waitFor(() => expect(screen.queryByText("physics.pdf")).not.toBeInTheDocument());

    // Settings persistence
    await user.click(screen.getByRole("button", { name: /Settings/i }));
    await waitFor(() => expect(screen.getByRole("button", { name: /Save Settings/i })).toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: /Save Settings/i }));
    await waitFor(() =>
      expect(screen.getByText("Settings saved and persisted to SQLite.")).toBeInTheDocument(),
    );
  });
});
