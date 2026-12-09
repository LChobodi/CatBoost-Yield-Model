"""
Offline-first loader for SentenceTransformer embeddings and HuggingFace tokenizers.

Tries the local cache (`local_files_only=True`) first so startup and queries make
zero network requests once the model is cached. Only downloads from Hugging Face
when the cache is missing and strict offline mode is disabled.
"""

import os
from chromadb.utils import embedding_functions
from huggingface_hub import try_to_load_from_cache
from transformers import AutoTokenizer

from config import EMBEDDING_MODEL, OFFLINE_MODE

_tokenizer = None
_embedding_fn = None


def _is_strict_offline(strict_offline: bool | None = None) -> bool:
    if strict_offline is not None:
        return strict_offline
    return (
        OFFLINE_MODE
        or os.environ.get("HF_HUB_OFFLINE", "").strip() == "1"
        or os.environ.get("TRANSFORMERS_OFFLINE", "").strip() == "1"
    )


def is_embedding_cached(model_name: str = EMBEDDING_MODEL) -> bool:
    """Return True if the embedding model weights/config exist in the local HF cache."""
    try:
        cached = try_to_load_from_cache(repo_id=model_name, filename="config.json")
        return isinstance(cached, str) and os.path.exists(cached)
    except Exception:
        return False


def get_embedding_function(
    model_name: str = EMBEDDING_MODEL,
    strict_offline: bool | None = None,
):
    """Return a Chroma embedding function loaded cache-first."""
    global _embedding_fn
    if _embedding_fn is not None:
        return _embedding_fn

    try:
        _embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=model_name,
            local_files_only=True,
        )
        return _embedding_fn
    except Exception as exc:
        if _is_strict_offline(strict_offline):
            raise RuntimeError(
                f"Embedding model '{model_name}' is not in the local cache and strict offline mode is active."
            ) from exc

    _embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=model_name,
        local_files_only=False,
    )
    return _embedding_fn


def get_tokenizer(
    model_name: str = EMBEDDING_MODEL,
    strict_offline: bool | None = None,
):
    """Return an AutoTokenizer loaded cache-first."""
    global _tokenizer
    if _tokenizer is not None:
        return _tokenizer

    try:
        _tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        return _tokenizer
    except Exception as exc:
        if _is_strict_offline(strict_offline):
            raise RuntimeError(
                f"Tokenizer for '{model_name}' is not in the local cache and strict offline mode is active."
            ) from exc

    _tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=False)
    return _tokenizer
