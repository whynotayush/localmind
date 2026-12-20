// Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

import type {
  AppSettings,
  AskResponse,
  ChatMessageItem,
  CollectionItem,
  ConversationSummary,
  DiagnosticsResponse,
  DocumentChunk,
  DocumentItem,
  EmbeddingStatus,
  IndexingJob,
  LLMConnectionStatus,
  SearchMode,
  SearchResponse,
  StatsResponse,
  UploadFileResult,
} from "./types";

export class ApiError extends Error {
  status: number;
  errorCode: string;

  constructor(message: string, status = 500, errorCode = "api_error") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.errorCode = errorCode;
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  const contentType = response.headers.get("content-type") ?? "";
  const isJson = contentType.includes("application/json");
  const payload = isJson ? await response.json() : null;

  if (!response.ok) {
    const message =
      (payload && (payload.message || payload.detail)) ||
      `Request failed with HTTP ${response.status}`;
    const code = (payload && payload.error) || "http_error";
    throw new ApiError(String(message), response.status, String(code));
  }
  return payload as T;
}

export const api = {
  getStats: () => requestJson<StatsResponse>("/api/stats"),
  getDiagnostics: () => requestJson<DiagnosticsResponse>("/api/diagnostics"),

  listCollections: () =>
    requestJson<{ collections: CollectionItem[] }>("/api/collections").then((r) => r.collections),
  createCollection: (name: string, description: string) =>
    requestJson<{ collection: CollectionItem }>("/api/collections", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, description }),
    }).then((r) => r.collection),
  deleteCollection: (collectionId: string) =>
    requestJson<{ deleted_collection_id: string }>(`/api/collections/${encodeURIComponent(collectionId)}`, {
      method: "DELETE",
    }),

  listDocuments: (params?: {
    collection_id?: string;
    file_type?: string;
    status?: string;
    search?: string;
  }) => {
    const qs = new URLSearchParams();
    if (params?.collection_id) qs.set("collection_id", params.collection_id);
    if (params?.file_type) qs.set("file_type", params.file_type);
    if (params?.status) qs.set("status", params.status);
    if (params?.search) qs.set("search", params.search);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return requestJson<{ documents: DocumentItem[] }>(`/api/documents${suffix}`).then(
      (r) => r.documents,
    );
  },

  uploadDocuments: async (
    files: File[],
    collectionId = "default",
    background = false,
  ): Promise<UploadFileResult[]> => {
    const form = new FormData();
    form.append("collection_id", collectionId);
    form.append("background", String(background));
    for (const file of files) {
      form.append("files", file);
    }
    const res = await requestJson<{ results: UploadFileResult[] }>("/api/documents/upload", {
      method: "POST",
      body: form,
    });
    return res.results;
  },

  importDirectory: (directoryPath: string, collectionId = "default", recursive = true) =>
    requestJson<{
      imported_count: number;
      duplicate_count: number;
      failed_count: number;
      skipped_count: number;
      failures: { filename: string; error: string }[];
    }>("/api/documents/import-directory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        directory_path: directoryPath,
        collection_id: collectionId,
        recursive,
      }),
    }),

  previewDocument: (documentId: string) =>
    requestJson<{ document: DocumentItem; chunks: DocumentChunk[]; truncated: boolean }>(
      `/api/documents/${encodeURIComponent(documentId)}/preview`,
    ),

  reindexDocument: (documentId: string) =>
    requestJson<{ document: DocumentItem; chunks_created: number }>(
      `/api/documents/${encodeURIComponent(documentId)}/reindex`,
      { method: "POST" },
    ),

  reindexAll: () =>
    requestJson<{
      total_documents: number;
      reindexed_count: number;
      failed_count: number;
    }>("/api/documents/reindex-all", { method: "POST" }),

  deleteDocument: (documentId: string) =>
    requestJson<{ deleted_document_id: string; vectors_removed: number }>(
      `/api/documents/${encodeURIComponent(documentId)}`,
      { method: "DELETE" },
    ),

  listJobs: () => requestJson<{ jobs: IndexingJob[] }>("/api/jobs").then((r) => r.jobs),

  search: (payload: {
    query: string;
    mode: SearchMode;
    top_k: number;
    collection_id?: string | null;
    file_types?: string[] | null;
    use_reranker?: boolean;
    rrf_k?: number;
  }) =>
    requestJson<SearchResponse>("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  ask: (payload: {
    question: string;
    conversation_id?: string | null;
    collection_id?: string | null;
    mode?: SearchMode;
    top_k?: number;
    use_reranker?: boolean;
  }) =>
    requestJson<AskResponse>("/api/chat/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  streamAsk: async (
    payload: {
      question: string;
      conversation_id?: string | null;
      collection_id?: string | null;
      mode?: SearchMode;
      top_k?: number;
      use_reranker?: boolean;
    },
    handlers: {
      onMeta?: (data: { conversation_id: string; retrieval: Record<string, unknown> }) => void;
      onToken?: (token: string) => void;
      onDone?: (data: AskResponse) => void;
    },
  ): Promise<void> => {
    const response = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok || !response.body) {
      let message = `Streaming request failed with HTTP ${response.status}`;
      try {
        const err = await response.json();
        message = err.message || err.detail || message;
      } catch {
        // ignore JSON parse failure
      }
      throw new ApiError(message, response.status);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() ?? "";

      for (const frame of frames) {
        let eventName = "message";
        let dataLine = "";
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLine += line.slice(5).trim();
          }
        }
        if (!dataLine) continue;
        const parsed = JSON.parse(dataLine);
        if (eventName === "meta" && handlers.onMeta) {
          handlers.onMeta(parsed);
        } else if (eventName === "token" && handlers.onToken) {
          handlers.onToken(String(parsed.token ?? ""));
        } else if (eventName === "done" && handlers.onDone) {
          handlers.onDone(parsed as AskResponse);
        }
      }
    }
  },

  listConversations: () =>
    requestJson<{ conversations: ConversationSummary[] }>("/api/chat/conversations").then(
      (r) => r.conversations,
    ),

  getConversation: (conversationId: string) =>
    requestJson<{ conversation: ConversationSummary; messages: ChatMessageItem[] }>(
      `/api/chat/conversations/${encodeURIComponent(conversationId)}`,
    ),

  deleteConversation: (conversationId: string) =>
    requestJson<{ deleted_conversation_id: string }>(
      `/api/chat/conversations/${encodeURIComponent(conversationId)}`,
      { method: "DELETE" },
    ),

  getSettings: () =>
    requestJson<{ settings: AppSettings }>("/api/settings").then((r) => r.settings),

  updateSettings: (updates: Partial<AppSettings>) =>
    requestJson<{ settings: AppSettings; embedding: EmbeddingStatus }>("/api/settings", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(updates),
    }),

  getEmbeddingStatus: () => requestJson<EmbeddingStatus>("/api/models/embedding"),
  downloadEmbeddingModel: () =>
    requestJson<{ status: EmbeddingStatus }>("/api/models/embedding/download", {
      method: "POST",
    }),
  clearEmbeddingCache: () =>
    requestJson<{ cleared_entries: number }>("/api/models/cache/clear", { method: "POST" }),
  getLLMStatus: () =>
    requestJson<{
      connection: LLMConnectionStatus;
      models: { name: string; parameter_size: string | null }[];
    }>("/api/models/llm"),
};
