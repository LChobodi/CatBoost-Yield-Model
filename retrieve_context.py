"""
Hybrid agricultural knowledge retrieval (Dense Vector + BM25 + Reranking).

Implements Section 7 & 10 requirements:
- Dense retrieval from ChromaDB combined with BM25 keyword scoring over the
  indexed corpus (via Reciprocal Rank Fusion + weighted fusion).
- Fetches RERANK_CANDIDATES (20-50) candidates and reranks to TOP_K (3-8).
- Normalizes crop aliases (e.g. paddy -> rice) and includes 'general' documents
  (such as soil/plant test kit guides) alongside crop-specific ones so hard crop
  filters do not hide relevant guidance.
- Falls back cleanly with explicit '_retrieval_fallback' labels when strict
  filters return too few results.
- Filters out low-relevance chunks below MIN_SIMILARITY.
"""

from collections import Counter
import math
import re

import chromadb

from config import (
    COLLECTION_NAME,
    CROP_ALIASES,
    HYBRID_BM25_WEIGHT,
    HYBRID_VECTOR_WEIGHT,
    MIN_SIMILARITY,
    RERANK_CANDIDATES,
    SUPPORTED_CROPS,
    TOP_K,
    VECTORSTORE_DIR,
)
from embeddings_loader import get_embedding_function

_collection = None


def _get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(VECTORSTORE_DIR))
        ef = get_embedding_function()
        _collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=ef,
        )
    return _collection


def reset_collection_cache():
    """Reset cached collection handle (useful after rebuilding vector store)."""
    global _collection
    _collection = None


def normalise_crop(crop: str | None) -> str | None:
    if not crop:
        return None
    crop_lower = crop.strip().lower()
    if crop_lower in CROP_ALIASES:
        return CROP_ALIASES[crop_lower]
    if crop_lower in SUPPORTED_CROPS:
        return crop_lower
    return None


def _tokenise(text: str) -> list[str]:
    return re.findall(r"[a-z0-9\u0D80-\u0DFF\u0B80-\u0BFF]+", text.lower())


def _bm25_scores(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Compute Okapi BM25 scores over a list of candidate documents."""
    if not docs:
        return []
    q_terms = _tokenise(query)
    if not q_terms:
        return [0.0] * len(docs)

    doc_tokens = [_tokenise(d) for d in docs]
    n_docs = len(doc_tokens)
    avgdl = sum(len(dt) for dt in doc_tokens) / max(1, n_docs)

    df: Counter[str] = Counter()
    for dt in doc_tokens:
        for term in set(dt):
            df[term] += 1

    scores: list[float] = []
    for dt in doc_tokens:
        dl = len(dt)
        tf = Counter(dt)
        score = 0.0
        for term in q_terms:
            if term not in tf:
                continue
            n_q = df.get(term, 0)
            idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
            freq = tf[term]
            denom = freq + k1 * (1.0 - b + b * (dl / max(1e-9, avgdl)))
            score += idf * ((freq * (k1 + 1.0)) / max(1e-9, denom))
        scores.append(score)
    return scores


def _build_where(crop_canonical: str | None, language: str | None, include_general: bool = True) -> dict | None:
    conditions: list[dict] = []
    if crop_canonical:
        if include_general:
            conditions.append({"crop": {"$in": [crop_canonical, "general"]}})
        else:
            conditions.append({"crop": {"$eq": crop_canonical}})
    if language:
        conditions.append({"language": {"$eq": language}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def _dense_query(collection, query: str, n: int, where: dict | None) -> list[dict]:
    total = collection.count()
    if total == 0:
        return []

    kwargs: dict = {
        "query_texts": [query],
        "n_results": min(n, total),
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        kwargs["where"] = where

    try:
        res = collection.query(**kwargs)
    except Exception as exc:
        print(f"[retrieve] ChromaDB query error: {exc}")
        return []

    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    out = []
    for cid, text, meta, dist in zip(ids, docs, metas, dists):
        sim = round(max(0.0, 1.0 - float(dist)), 4)
        out.append(
            {
                "chunk_id": cid,
                "text": text,
                "metadata": dict(meta or {}),
                "similarity": sim,
            }
        )
    return out


def _bm25_corpus_candidates(collection, query: str, where: dict | None, limit: int) -> list[dict]:
    """Run BM25 over filtered corpus items so exact agricultural terms aren't missed."""
    try:
        kwargs: dict = {"include": ["documents", "metadatas"]}
        if where:
            kwargs["where"] = where
        res = collection.get(**kwargs)
    except Exception:
        return []

    ids = res.get("ids", [])
    docs = res.get("documents", [])
    metas = res.get("metadatas", [])
    if not docs:
        return []

    scores = _bm25_scores(query, docs)
    ranked = sorted(
        zip(ids, docs, metas, scores),
        key=lambda x: x[3],
        reverse=True,
    )[:limit]

    out = []
    for cid, text, meta, score in ranked:
        if score <= 0:
            continue
        out.append(
            {
                "chunk_id": cid,
                "text": text,
                "metadata": dict(meta or {}),
                "bm25_score": round(float(score), 4),
            }
        )
    return out


def _rerank_hybrid(
    query: str,
    dense_hits: list[dict],
    bm25_hits: list[dict],
    crop_canonical: str | None,
) -> list[dict]:
    """
    Fuse dense + BM25 candidates via Reciprocal Rank Fusion + normalized scores
    and boost exact crop/term matches.
    """
    by_id: dict[str, dict] = {}
    dense_rank: dict[str, int] = {}
    bm25_rank: dict[str, int] = {}

    for rank, item in enumerate(dense_hits, start=1):
        cid = item["chunk_id"]
        dense_rank[cid] = rank
        by_id[cid] = {
            "chunk_id": cid,
            "text": item["text"],
            "metadata": item["metadata"],
            "similarity": item["similarity"],
            "bm25_score": 0.0,
        }

    max_bm25 = max((h["bm25_score"] for h in bm25_hits), default=1.0) or 1.0
    for rank, item in enumerate(bm25_hits, start=1):
        cid = item["chunk_id"]
        bm25_rank[cid] = rank
        if cid not in by_id:
            by_id[cid] = {
                "chunk_id": cid,
                "text": item["text"],
                "metadata": item["metadata"],
                "similarity": 0.0,
                "bm25_score": item["bm25_score"],
            }
        else:
            by_id[cid]["bm25_score"] = item["bm25_score"]

    q_terms = set(_tokenise(query))
    scored: list[dict] = []
    for cid, item in by_id.items():
        # Filter out pure-dense hits below threshold unless strong BM25 match
        if item["similarity"] < MIN_SIMILARITY and item["bm25_score"] <= 0.0:
            continue

        rrf = 0.0
        if cid in dense_rank:
            rrf += HYBRID_VECTOR_WEIGHT / (60.0 + dense_rank[cid])
        if cid in bm25_rank:
            rrf += HYBRID_BM25_WEIGHT / (60.0 + bm25_rank[cid])

        norm_bm25 = item["bm25_score"] / max_bm25
        # Subtle crop & exact-term rerank bonus
        text_lower = item["text"].lower()
        crops_covered = str(item["metadata"].get("crops_covered", "")).lower()
        crop_bonus = 0.0
        if crop_canonical and (
            item["metadata"].get("crop") == crop_canonical
            or crop_canonical in crops_covered
            or crop_canonical in text_lower
            or (crop_canonical == "rice" and "paddy" in text_lower)
        ):
            crop_bonus = 0.08

        doc_terms = set(_tokenise(text_lower))
        term_coverage = len(q_terms & doc_terms) / max(1, len(q_terms))

        rerank_score = (
            HYBRID_VECTOR_WEIGHT * item["similarity"]
            + HYBRID_BM25_WEIGHT * norm_bm25
            + 0.15 * term_coverage
            + crop_bonus
            + rrf
        )
        item["rerank_score"] = round(rerank_score, 4)
        scored.append(item)

    scored.sort(key=lambda c: c["rerank_score"], reverse=True)
    return scored


def retrieve(
    query: str,
    filters: dict | None = None,
    top_k: int = TOP_K,
    rerank_candidates: int = RERANK_CANDIDATES,
) -> list[dict]:
    """
    Hybrid retrieval (Dense + BM25 + Reranking) with metadata filter fallback.
    """
    try:
        collection = _get_collection()
    except Exception as exc:
        print(f"[retrieve] Could not open ChromaDB collection: {exc}")
        return []

    if collection.count() == 0:
        return []

    crop_canonical = normalise_crop(filters.get("crop")) if filters else None
    language_filter = filters.get("language") if filters else None

    # 1. Filtered retrieval (includes both specific crop and 'general' guides)
    where = _build_where(crop_canonical, language_filter, include_general=True)
    dense_hits = _dense_query(collection, query, rerank_candidates, where)
    bm25_hits = _bm25_corpus_candidates(collection, query, where, rerank_candidates)
    ranked = _rerank_hybrid(query, dense_hits, bm25_hits, crop_canonical)
    fallback_label = ""

    # 2. Fallback: drop crop filter (keep language) if insufficient passages
    if len(ranked) < 2 and crop_canonical and language_filter:
        fb_where = _build_where(None, language_filter)
        dense_hits = _dense_query(collection, query, rerank_candidates, fb_where)
        bm25_hits = _bm25_corpus_candidates(collection, query, fb_where, rerank_candidates)
        ranked = _rerank_hybrid(query, dense_hits, bm25_hits, crop_canonical)
        fallback_label = "crop_filter_relaxed"

    # 3. Fallback: drop all metadata filters (e.g. multilingual query against EN corpus)
    if len(ranked) < 2 and (crop_canonical or language_filter):
        dense_hits = _dense_query(collection, query, rerank_candidates, None)
        bm25_hits = _bm25_corpus_candidates(collection, query, None, rerank_candidates)
        ranked = _rerank_hybrid(query, dense_hits, bm25_hits, crop_canonical)
        fallback_label = "all_filters_relaxed"

    if fallback_label:
        for c in ranked:
            c["metadata"]["_retrieval_fallback"] = fallback_label

    return ranked[:top_k]
