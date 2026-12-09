"""
Build or incrementally update the Chroma vector store from processed documents.

Implements Section 6, 7 & 10 requirements:
- Token-aware chunking using the embedding model's tokenizer (400-800 tokens,
  10-20% overlap, preserving page boundaries and preferring sentence/line breaks).
- Incremental / versioned indexing: skips chunks already present by stable ID
  (document_id + page + chunk + content_hash), and removes superseded chunks if
  a document's content changed or status == 'superseded'.
- Never silently wipes the vector store; requires explicit --rebuild --yes.
- Compatible with ChromaDB >= 0.5 and older list_collections() return formats.
"""

import argparse
import json
import re

import chromadb

from config import (
    CHUNK_OVERLAP_TOKENS,
    CHUNK_TOKENS,
    COLLECTION_NAME,
    MIN_CHUNK_TOKENS,
    PROCESSED_CHUNKS_DIR,
    VECTORSTORE_DIR,
)
from embeddings_loader import get_embedding_function, get_tokenizer


def _get_tokenizer():
    return get_tokenizer()


def count_tokens(text: str) -> int:
    tok = _get_tokenizer()
    return len(tok.encode(text, add_special_tokens=False))


def split_text_token_aware(
    text: str,
    max_tokens: int = CHUNK_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
) -> list[dict]:
    """
    Split page text into token-bounded chunks with sentence/paragraph awareness.

    Returns a list of {"text": str, "token_count": int}.
    """
    # Split into sentences/lines first so tables and sentences stay intact when possible
    units = [u.strip() for u in re.split(r"(?<=[.!?])\s+|\n{2,}", text) if u.strip()]
    if not units:
        return []

    chunks: list[dict] = []
    current_units: list[str] = []
    current_tokens = 0

    for unit in units:
        u_tokens = count_tokens(unit)

        # If a single unit (e.g. large table) exceeds max_tokens, split by token IDs
        if u_tokens > max_tokens:
            if current_units:
                chunk_text = "\n\n".join(current_units).strip()
                chunks.append({"text": chunk_text, "token_count": count_tokens(chunk_text)})
                current_units = []
                current_tokens = 0

            tok = _get_tokenizer()
            ids = tok.encode(unit, add_special_tokens=False)
            step = max(1, max_tokens - overlap_tokens)
            for start in range(0, len(ids), step):
                sub_ids = ids[start : start + max_tokens]
                sub_text = tok.decode(sub_ids, skip_special_tokens=True).strip()
                if sub_text:
                    chunks.append({"text": sub_text, "token_count": len(sub_ids)})
            continue

        if current_tokens + u_tokens > max_tokens and current_units:
            chunk_text = "\n\n".join(current_units).strip()
            chunks.append({"text": chunk_text, "token_count": count_tokens(chunk_text)})

            # Retain trailing units up to overlap_tokens
            overlap_buf: list[str] = []
            overlap_count = 0
            for prev in reversed(current_units):
                pt = count_tokens(prev)
                if overlap_count + pt <= overlap_tokens:
                    overlap_buf.insert(0, prev)
                    overlap_count += pt
                else:
                    break
            current_units = overlap_buf
            current_tokens = overlap_count

        current_units.append(unit)
        current_tokens += u_tokens

    if current_units:
        chunk_text = "\n\n".join(current_units).strip()
        tok_cnt = count_tokens(chunk_text)
        # Merge short trailing chunk with previous if feasible
        if tok_cnt < MIN_CHUNK_TOKENS and chunks:
            merged = chunks[-1]["text"] + "\n\n" + chunk_text
            if count_tokens(merged) <= int(max_tokens * 1.25):
                chunks[-1] = {"text": merged, "token_count": count_tokens(merged)}
            else:
                chunks.append({"text": chunk_text, "token_count": tok_cnt})
        else:
            chunks.append({"text": chunk_text, "token_count": tok_cnt})

    return chunks


def collection_exists(client: chromadb.ClientAPI, name: str) -> bool:
    collections = client.list_collections()
    return any((c.name if hasattr(c, "name") else c) == name for c in collections)


def sanitise_metadata(meta: dict) -> dict:
    safe: dict = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)):
            safe[k] = v
        elif v is None:
            safe[k] = ""
        else:
            safe[k] = str(v)
    return safe


def build_index(rebuild: bool = False):
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTORSTORE_DIR))
    ef = get_embedding_function()

    exists = collection_exists(client, COLLECTION_NAME)
    if rebuild and exists:
        print(f"Deleting existing collection '{COLLECTION_NAME}' (--rebuild confirmed)...")
        client.delete_collection(COLLECTION_NAME)
        exists = False

    if exists:
        collection = client.get_collection(name=COLLECTION_NAME, embedding_function=ef)
        print(f"Opened collection '{COLLECTION_NAME}' ({collection.count()} existing chunks).")
    else:
        collection = client.create_collection(
            name=COLLECTION_NAME,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )
        print(f"Created collection '{COLLECTION_NAME}'.")

    json_files = sorted(PROCESSED_CHUNKS_DIR.glob("*.json"))
    if not json_files:
        print("No processed documents found. Run ingest_documents.py first.")
        return

    existing_data = collection.get(include=["metadatas"]) if collection.count() > 0 else {"ids": [], "metadatas": []}
    existing_ids = set(existing_data.get("ids", []))

    total_added = 0
    total_skipped = 0
    total_removed = 0

    for json_path in json_files:
        with open(json_path, encoding="utf-8") as fh:
            document = json.load(fh)

        base_meta = document["metadata"]
        doc_id = base_meta.get("document_id", json_path.stem)
        status = base_meta.get("status", "unverified")
        doc_hash = base_meta.get("document_content_hash", "")

        # Remove superseded documents or outdated versions of this document_id
        stale_ids = [
            cid
            for cid, cmeta in zip(existing_data.get("ids", []), existing_data.get("metadatas", []))
            if cmeta
            and cmeta.get("document_id") == doc_id
            and (status == "superseded" or cmeta.get("document_content_hash") != doc_hash)
        ]
        if stale_ids:
            collection.delete(ids=stale_ids)
            existing_ids -= set(stale_ids)
            total_removed += len(stale_ids)
            print(f"  Removed {len(stale_ids)} stale/superseded chunks for {doc_id}.")

        if status == "superseded":
            print(f"  Skipping superseded document: {doc_id}")
            continue

        for page in document["pages"]:
            page_num = page["page"]
            page_hash = page.get("content_hash", "")
            chunks = split_text_token_aware(page["text"])

            for chunk_idx, chunk_obj in enumerate(chunks):
                chunk_id = f"{doc_id}::p{page_num}::c{chunk_idx}::{page_hash}"
                if chunk_id in existing_ids:
                    total_skipped += 1
                    continue

                chunk_meta = sanitise_metadata(
                    {
                        **base_meta,
                        "chunk_id": chunk_id,
                        "page": page_num,
                        "chunk_index": chunk_idx,
                        "token_count": chunk_obj["token_count"],
                        "page_content_hash": page_hash,
                    }
                )
                collection.add(
                    ids=[chunk_id],
                    documents=[chunk_obj["text"]],
                    metadatas=[chunk_meta],
                )
                existing_ids.add(chunk_id)
                total_added += 1

    print("\nVector store update complete:")
    print(f"  Added   : {total_added}")
    print(f"  Skipped : {total_skipped}")
    print(f"  Removed : {total_removed}")
    print(f"  Total   : {collection.count()} chunks in '{COLLECTION_NAME}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build or incrementally update the Smart Agri Chroma vector store."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and rebuild the collection from scratch.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm destructive --rebuild non-interactively.",
    )
    args = parser.parse_args()

    if args.rebuild and not args.yes:
        reply = input(
            f"WARNING: This will delete '{COLLECTION_NAME}' and rebuild from scratch. "
            "Type 'yes' to confirm: "
        )
        if reply.strip().lower() != "yes":
            print("Aborted.")
            raise SystemExit(0)

    build_index(rebuild=args.rebuild)
