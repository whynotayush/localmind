# Retrieval & Ranking Design

LocalMind implements its complete retrieval stack from first principles.

## 1. Structure-Aware Chunking (`localmind.chunking`)

- Never merges content across distinct pages (`PDF`), slides (`PPTX`), sheets (`XLSX`), or top-level sections (`DOCX`, `Markdown`, `HTML`).
- Splits text hierarchically: **Paragraphs -> Sentences -> Words -> Hard slice** (only for unbroken oversized tokens).
- Applies configurable overlap (`LOCALMIND_CHUNK_OVERLAP`, default `120` chars) with word-aligned tail slicing when a single sentence exceeds the overlap window.
- Assigns deterministic UUIDv5 chunk IDs derived from `(document_id, chunk_position, content_hash)` and filters empty or exact-duplicate chunks.

## 2. Custom Vector Store (`localmind.retrieval.vector_store`)

- Stores L2-normalized `float32` vectors in `<data_dir>/vectors/embeddings.npy` alongside metadata arrays in `index_meta.json`.
- Scans the matrix in `4096`-row blocks via `numpy.load(..., mmap_mode="r")` so large corpora do not exhaust RAM on 8 GB hosts.
- Enforces metadata filters (`collection_id`, `document_ids`, `file_types`) prior to block matrix multiplication.
- Validates embedding dimensions on every upsert and search; mixing embeddings from different models raises `EmbeddingModelMismatchError` (`HTTP 409`) until the user reindexes.
- Uses an abstract `VectorIndex` protocol so approximate nearest-neighbor (ANN) backends can replace exact cosine search cleanly in the future.

## 3. Keyword Search (`localmind.retrieval.keyword_search`)

- Uses SQLite **FTS5** (`unicode61 remove_diacritics 2`) with column weights (`filename=1.5`, `section_heading=1.2`, `text=1.0`) via `bm25()`.
- Normalizes user queries into quoted exact phrases, hyphen/underscore/digit identifiers (e.g., `ERR-AUTH-4019`), and lowercase keywords.
- Executes a strict `AND` / phrase query first and supplements with a relaxed `OR` pass when fewer than `top_k` results are matched.
- Includes a tested pure-Python Okapi BM25 fallback (`k1=1.5, b=0.75`) when FTS5 is unavailable.

## 4. Hybrid Fusion & Optional Reranking (`localmind.ranking`)

- Semantic and keyword searches run independently to gather candidate pools (`semantic_candidates`, `keyword_candidates`).
- Raw cosine similarities and BM25 scores are **never** added or averaged directly. Instead, ranks are combined via **Reciprocal Rank Fusion (RRF)**:

  $$\text{RRF}(d) = \sum_{r \in \{\text{semantic}, \text{keyword}\}} \frac{1}{k + \text{rank}_r(d)}$$

  with default $k = 60$.
- Near-duplicate chunk contents are eliminated before final ranking.
- An optional second-stage reranker (`LOCALMIND_RERANKER_ENABLED`) supports CPU-light `lexical` overlap/bigram scoring and optional `cross_encoder` (`FastEmbed TextCrossEncoder`, gracefully falling back to `lexical` if weights are not installed).

## 5. Evaluation Suite (`localmind.evaluation`)

Run the reproducible retrieval evaluation and vector scale benchmark locally:

```bash
python scripts/evaluate_retrieval.py --k 3 --provider hash
```

Measured metrics:
- `Recall@K`
- `Precision@K`
- `MRR` (Mean Reciprocal Rank)
- `nDCG@K`
- Mean & P95 retrieval latency (ms)
