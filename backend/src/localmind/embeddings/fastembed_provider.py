# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Lazy CPU ONNX embedding provider using FastEmbed with explicit download control."""

from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from localmind.core.errors import EmbeddingError
from localmind.embeddings.base import (
    SUPPORTED_EMBEDDING_MODELS,
    Float32Matrix,
    l2_normalize_rows,
)

logger = logging.getLogger("localmind.embeddings")


class FastEmbedProvider:
    """CPU-first embedding provider backed by FastEmbed, with an ONNX Runtime fallback.

    Models are loaded lazily and are never downloaded automatically unless
    allow_download=True or auto_download=True is explicitly configured.
    """

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: Path,
        auto_download: bool = False,
        threads: int | None = None,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._auto_download = auto_download
        self._threads = threads
        self._fastembed_model: Any = None
        self._ort_session: Any = None
        self._vocab: dict[str, int] | None = None

        spec = SUPPORTED_EMBEDDING_MODELS.get(model_name)
        self._dimension = spec.dimension if spec is not None else 384

    @property
    def provider_name(self) -> str:
        return "fastembed"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def is_loaded(self) -> bool:
        return self._fastembed_model is not None or self._ort_session is not None

    @property
    def _local_onnx_dir(self) -> Path:
        safe_slug = self._model_name.replace("/", "--")
        return self._cache_dir / "onnx_models" / safe_slug

    def is_model_available_locally(self) -> bool:
        """Check whether model artifacts already exist in local cache without downloading."""
        if (self._local_onnx_dir / "model.onnx").is_file() and (
            self._local_onnx_dir / "vocab.txt"
        ).is_file():
            return True

        fastembed_cache = self._cache_dir / "fastembed"
        if not fastembed_cache.exists():
            return False
        slug_hint = self._model_name.split("/")[-1].lower()
        return any(slug_hint in str(path).lower() for path in fastembed_cache.rglob("*.onnx"))

    def ensure_ready(self, *, allow_download: bool = False) -> None:
        """Lazily initialize FastEmbed or ONNX Runtime session, enforcing download policy."""
        if self.is_loaded:
            return

        can_download = allow_download or self._auto_download
        if not self.is_model_available_locally() and not can_download:
            raise EmbeddingError(
                f"Embedding model '{self._model_name}' is not cached locally and automatic "
                "downloads are disabled. Download it explicitly from Settings -> Models or "
                "switch LOCALMIND_EMBEDDING_PROVIDER=hash for offline deterministic mode.",
                details={"model_name": self._model_name, "download_required": True},
            )

        if self._try_init_fastembed(can_download=can_download):
            return

        # Fallback to direct ONNX Runtime + pure-Python WordPiece (helpful when fastembed
        # native tokenizers wheel is unavailable on platforms such as Android/Termux)
        self._init_direct_onnx(can_download=can_download)

    def _try_init_fastembed(self, *, can_download: bool) -> bool:
        try:
            from fastembed import TextEmbedding
        except ImportError:
            return False

        cache_path = self._cache_dir / "fastembed"
        cache_path.mkdir(parents=True, exist_ok=True)
        try:
            logger.info("Initializing FastEmbed model=%s", self._model_name)
            self._fastembed_model = TextEmbedding(
                model_name=self._model_name,
                cache_dir=str(cache_path),
                threads=self._threads,
                local_files_only=not can_download,
            )
            probe = list(self._fastembed_model.embed(["dimension probe"]))
            if probe:
                self._dimension = len(probe[0])
            return True
        except Exception as exc:
            if (self._local_onnx_dir / "model.onnx").is_file():
                logger.warning("FastEmbed init failed (%s); falling back to direct ONNX.", exc)
                return False
            raise EmbeddingError(
                f"Failed to initialize FastEmbed model '{self._model_name}': {exc}"
            ) from exc

    def _init_direct_onnx(self, *, can_download: bool) -> None:
        try:
            import onnxruntime as ort_mod

            ort: Any = ort_mod
        except ImportError as exc:
            raise EmbeddingError(
                "Neither fastembed nor onnxruntime is installed. "
                "Install optional embeddings dependencies or switch provider to 'hash'."
            ) from exc

        model_dir = self._local_onnx_dir
        onnx_path = model_dir / "model.onnx"
        vocab_path = model_dir / "vocab.txt"

        if not (onnx_path.is_file() and vocab_path.is_file()):
            if not can_download:
                raise EmbeddingError(
                    f"ONNX artifacts for '{self._model_name}' were not found in '{model_dir}'."
                )
            self._download_direct_onnx_artifacts(model_dir, onnx_path, vocab_path)

        sess_opts = ort.SessionOptions()
        if self._threads:
            sess_opts.intra_op_num_threads = self._threads
        self._ort_session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._vocab = _load_wordpiece_vocab(vocab_path)

    def _download_direct_onnx_artifacts(
        self, model_dir: Path, onnx_path: Path, vocab_path: Path
    ) -> None:
        spec = SUPPORTED_EMBEDDING_MODELS.get(self._model_name)
        if spec is None or not spec.hf_repo:
            raise EmbeddingError(
                f"Direct ONNX download is not configured for model '{self._model_name}'."
            )
        model_dir.mkdir(parents=True, exist_ok=True)
        base_url = f"https://huggingface.co/{spec.hf_repo}/resolve/main"
        targets = [
            (f"{base_url}/{spec.onnx_filename}", onnx_path),
            (f"{base_url}/vocab.txt", vocab_path),
        ]
        for url, dest in targets:
            if not url.startswith("https://huggingface.co/"):
                raise EmbeddingError("Refusing non-HTTPS model URL.")
            tmp_dest = dest.with_suffix(dest.suffix + ".part")
            try:
                logger.info("Downloading embedding artifact %s", dest.name)
                with (
                    httpx.Client(timeout=120.0, follow_redirects=True) as client,
                    client.stream("GET", url, headers={"User-Agent": "localmind/0.1.0"}) as resp,
                    tmp_dest.open("wb") as out,
                ):
                    resp.raise_for_status()
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        out.write(chunk)
                tmp_dest.replace(dest)
            except Exception as exc:
                tmp_dest.unlink(missing_ok=True)
                raise EmbeddingError(f"Failed downloading '{dest.name}': {exc}") from exc

    def embed_texts(self, texts: list[str], *, is_query: bool = False) -> Float32Matrix:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)

        self.ensure_ready(allow_download=False)

        prepared = texts
        if is_query and "bge" in self._model_name.lower():
            prepared = [
                f"Represent this sentence for searching relevant passages: {t}" for t in texts
            ]
        elif "e5" in self._model_name.lower():
            prefix = "query: " if is_query else "passage: "
            prepared = [f"{prefix}{t}" for t in texts]

        if self._fastembed_model is not None:
            vectors = [
                np.asarray(vec, dtype=np.float32) for vec in self._fastembed_model.embed(prepared)
            ]
            return l2_normalize_rows(np.vstack(vectors))

        return self._embed_direct_onnx(prepared)

    def _embed_direct_onnx(self, texts: list[str]) -> Float32Matrix:
        if self._ort_session is None or self._vocab is None:
            raise EmbeddingError("ONNX Runtime session is not initialized.")
        input_ids, attention_mask, token_type_ids = _encode_wordpiece_batch(
            texts, vocab=self._vocab, max_length=512
        )
        feeds: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        input_names = {inp.name for inp in self._ort_session.get_inputs()}
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = token_type_ids

        outputs = self._ort_session.run(None, feeds)
        token_embeddings = np.asarray(outputs[0], dtype=np.float32)
        if token_embeddings.ndim == 2:
            return l2_normalize_rows(token_embeddings)

        # Mean pooling with attention mask (or CLS for BGE if configured)
        if "bge" in self._model_name.lower():
            pooled = token_embeddings[:, 0, :]
        else:
            mask_expanded = np.expand_dims(attention_mask.astype(np.float32), axis=-1)
            summed = np.sum(token_embeddings * mask_expanded, axis=1)
            counts = np.clip(np.sum(mask_expanded, axis=1), a_min=1e-9, a_max=None)
            pooled = summed / counts
        self._dimension = int(pooled.shape[1])
        return l2_normalize_rows(pooled)

    def unload(self) -> None:
        self._fastembed_model = None
        self._ort_session = None
        self._vocab = None


def _load_wordpiece_vocab(vocab_path: Path) -> dict[str, int]:
    vocab: dict[str, int] = {}
    with vocab_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            vocab[line.rstrip("\r\n")] = idx
    return vocab


def _basic_tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    return re.findall(r"[a-z0-9]+|[^\w\s]", text)


def _wordpiece_tokenize(token: str, vocab: dict[str, int], unk_id: int) -> list[int]:
    if len(token) > 100:
        return [unk_id]
    ids: list[int] = []
    start = 0
    while start < len(token):
        end = len(token)
        found: int | None = None
        while start < end:
            sub = token[start:end]
            if start > 0:
                sub = f"##{sub}"
            if sub in vocab:
                found = vocab[sub]
                break
            end -= 1
        if found is None:
            return [unk_id]
        ids.append(found)
        start = end
    return ids


def _encode_wordpiece_batch(
    texts: list[str],
    *,
    vocab: dict[str, int],
    max_length: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cls_id = vocab.get("[CLS]", 101)
    sep_id = vocab.get("[SEP]", 102)
    pad_id = vocab.get("[PAD]", 0)
    unk_id = vocab.get("[UNK]", 100)

    encoded_rows: list[list[int]] = []
    max_len = 0
    for text in texts:
        ids = [cls_id]
        for tok in _basic_tokenize(text):
            ids.extend(_wordpiece_tokenize(tok, vocab, unk_id))
            if len(ids) >= max_length - 1:
                ids = ids[: max_length - 1]
                break
        ids.append(sep_id)
        encoded_rows.append(ids)
        max_len = max(max_len, len(ids))

    batch_size = len(encoded_rows)
    input_ids = np.full((batch_size, max_len), pad_id, dtype=np.int64)
    attention_mask = np.zeros((batch_size, max_len), dtype=np.int64)
    token_type_ids = np.zeros((batch_size, max_len), dtype=np.int64)

    for i, row in enumerate(encoded_rows):
        input_ids[i, : len(row)] = row
        attention_mask[i, : len(row)] = 1

    return input_ids, attention_mask, token_type_ids
