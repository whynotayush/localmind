// Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

export type SearchMode = "hybrid" | "semantic" | "keyword";

export interface CollectionItem {
  id: string;
  name: string;
  description: string;
  created_at: string;
  updated_at: string;
  document_count: number;
  chunk_count: number;
}

export interface DocumentItem {
  id: string;
  collection_id: string;
  filename: string;
  normalized_filename: string;
  file_type: string;
  file_size_bytes: number;
  sha256: string;
  storage_path: string;
  status: string;
  error_message: string | null;
  page_count: number | null;
  slide_count: number | null;
  sheet_count: number | null;
  chunk_count: number;
  metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
  indexed_at: string | null;
}

export interface DocumentChunk {
  id: string;
  document_id: string;
  collection_id: string;
  filename: string;
  source_location: string;
  page_number: number | null;
  slide_number: number | null;
  sheet_name: string | null;
  section_heading: string | null;
  chunk_position: number;
  text: string;
  content_hash: string;
  char_count: number;
  created_at: string;
}

export interface IndexingJob {
  id: string;
  document_id: string | null;
  collection_id: string;
  job_type: string;
  status: string;
  total_steps: number;
  completed_steps: number;
  message: string;
  error_message: string | null;
  created_at: string;
  updated_at: string;
  finished_at: string | null;
}

export interface UploadFileResult {
  filename: string;
  status: string;
  duplicate: boolean;
  chunks_created?: number;
  document?: DocumentItem;
  job?: IndexingJob | null;
  error?: string;
  error_code?: string;
  details?: Record<string, unknown>;
}

export interface SearchHit {
  rank: number;
  score: number;
  chunk_id: string;
  document_id: string;
  collection_id: string;
  filename: string;
  file_type: string | null;
  source_location: string;
  display_label: string;
  page_number: number | null;
  slide_number: number | null;
  sheet_name: string | null;
  section_heading: string | null;
  chunk_position: number;
  excerpt: string;
  text: string;
  semantic_rank: number | null;
  semantic_score: number | null;
  keyword_rank: number | null;
  keyword_score: number | null;
  rrf_score: number | null;
  rerank_score: number | null;
}

export interface SearchResponse {
  mode: SearchMode;
  query: string;
  results: SearchHit[];
  diagnostics: Record<string, unknown>;
}

export interface VerifiedCitation {
  citation_id: number;
  document_id: string;
  collection_id: string;
  chunk_id: string;
  filename: string;
  source_location: string;
  page_number: number | null;
  slide_number: number | null;
  sheet_name: string | null;
  section_heading: string | null;
  excerpt: string;
  display_label: string;
  score: number;
}

export interface ConversationSummary {
  id: string;
  title: string;
  collection_id: string | null;
  created_at: string;
  updated_at: string;
}

export interface ChatMessageItem {
  id: string;
  conversation_id: string;
  role: "user" | "assistant";
  content: string;
  citations: VerifiedCitation[];
  diagnostics: Record<string, unknown>;
  created_at: string;
}

export interface AskResponse {
  conversation_id: string;
  message_id: string;
  answer: string;
  citations: VerifiedCitation[];
  insufficient_evidence: boolean;
  diagnostics: Record<string, unknown>;
}

export interface SupportedEmbeddingModel {
  model_name: string;
  dimension: number;
  size_mb_approx: number;
  multilingual: boolean;
  description: string;
}

export interface EmbeddingStatus {
  provider: string;
  model_name: string;
  dimension: number;
  loaded: boolean;
  available_locally: boolean;
  auto_download: boolean;
  compatible_with_index: boolean;
  mismatch_reason: string | null;
  indexed_metadata: {
    provider: string;
    model_name: string;
    dimension: number;
    chunk_count: number;
    updated_at: string;
  } | null;
  supported_models: SupportedEmbeddingModel[];
}

export interface LLMConnectionStatus {
  provider: string;
  base_url: string | null;
  available: boolean;
  selected_model: string;
  selected_model_installed: boolean;
  installed_models: string[];
  error: string | null;
}

export interface StatsResponse {
  counts: {
    total_documents: number;
    indexed_documents: number;
    failed_documents: number;
    total_bytes: number;
    total_collections: number;
    total_chunks: number;
    total_conversations: number;
    fts5_available: boolean;
  };
  vector_index: {
    count: number;
    dimension: number;
  };
  embedding: EmbeddingStatus;
  llm: LLMConnectionStatus;
  recent_jobs: IndexingJob[];
  collections: CollectionItem[];
}

export interface AppSettings {
  host: string;
  port: number;
  data_dir: string;
  max_upload_size_mb: number;
  chunk_size: number;
  chunk_overlap: number;
  min_chunk_chars: number;
  embedding_provider: "fastembed" | "hash";
  embedding_model: string;
  embedding_auto_download: boolean;
  embedding_batch_size: number;
  semantic_candidates: number;
  keyword_candidates: number;
  rrf_k: number;
  final_top_k: number;
  reranker_enabled: boolean;
  reranker_provider: "lexical" | "cross_encoder";
  llm_provider: "ollama" | "mock" | "none";
  ollama_base_url: string;
  ollama_model: string;
  llm_temperature: number;
  llm_timeout_seconds: number;
  max_context_chars: number;
  log_content: boolean;
}

export interface DiagnosticsResponse {
  app: {
    version: string;
    python_version: string;
    platform: string;
    pid: number;
    process_rss_mb: number | null;
  };
  privacy: {
    localhost_only_default: boolean;
    host_binding: string;
    log_content: boolean;
    telemetry_enabled: boolean;
    auto_download_models: boolean;
  };
  storage: {
    data_dir: string;
    db_size_bytes: number;
    documents_size_bytes: number;
    vectors_size_bytes: number;
    cache_size_bytes: number;
    disk_free_gb: number;
  };
  database: {
    sqlite_version: string;
    fts5_available: boolean;
    schema_version: number;
    recovered_interrupted_jobs: number;
  };
  vector_index: {
    count: number;
    dimension: number;
    scan_block_size: number;
  };
  embedding: EmbeddingStatus;
  llm: LLMConnectionStatus;
}
