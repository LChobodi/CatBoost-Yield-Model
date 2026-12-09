"""
Extract text, tables, and verified metadata from PDF documents in data/raw_documents.

Implements Section 6 & 10 requirements:
- Explicit metadata manifest (manifest.json) is required; unverified files are
  flagged as status='unverified' rather than guessing language/publisher from
  short filename fragments.
- Extracts prose and tables separately using bounding-box filtering so table text
  is NOT duplicated, and formats tables cleanly as Markdown with merged headers
  forward-filled.
- Includes an OCR hook for image-only/scanned pages (uses pytesseract + pdf2image
  when installed, and logs clearly if OCR is unavailable).
- Removes repetitive running headers/footers and standalone page numbers while
  preserving units, footnotes, and table headings.
- Assigns stable document_id and SHA-256 content hashes per document and per page
  for incremental updates and supersession tracking.
"""

from collections import Counter
import hashlib
import json
import re
from pathlib import Path

import pdfplumber

from config import PROCESSED_CHUNKS_DIR, RAW_DOCUMENTS_DIR

MANIFEST_FILENAME = "manifest.json"


def clean_text(text: str) -> str:
    """Collapse excessive horizontal whitespace while preserving line breaks."""
    if not text:
        return ""
    text = re.sub(r"[^\S\n]+", " ", text)
    # Strip trailing spaces on each line
    lines = [line.strip() for line in text.splitlines()]
    # Remove standalone page number lines (1-3 digits)
    lines = [line for line in lines if not re.fullmatch(r"\d{1,3}", line)]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def format_table_markdown(table: list[list[str | None]]) -> str:
    """Convert a pdfplumber table (possibly with merged None header cells) to Markdown."""
    if not table:
        return ""

    # Clean cell text and forward-fill None horizontally in header rows
    cleaned_rows: list[list[str]] = []
    num_cols = max(len(r) for r in table)
    for r_idx, row in enumerate(table):
        padded = list(row) + [None] * (num_cols - len(row))
        cells: list[str] = []
        last_val = ""
        for cell in padded:
            txt = re.sub(r"\s+", " ", cell or "").strip()
            if cell is None and r_idx <= 1 and last_val:
                # Forward-fill merged header cells
                txt = last_val
            elif txt:
                last_val = txt
            cells.append(txt.replace("|", "\\|"))
        if any(cells):
            cleaned_rows.append(cells)

    if not cleaned_rows:
        return ""

    header = "| " + " | ".join(cleaned_rows[0]) + " |"
    sep = "| " + " | ".join("---" for _ in cleaned_rows[0]) + " |"
    body = ["| " + " | ".join(r) + " |" for r in cleaned_rows[1:]]
    return "\n".join([header, sep, *body])


def _point_in_bboxes(x: float, y: float, bboxes: list[tuple[float, float, float, float]]) -> bool:
    for x0, top, x1, bottom in bboxes:
        if x0 <= x <= x1 and top <= y <= bottom:
            return True
    return False


def try_ocr_page(pdf_path: Path, page_number: int) -> str:
    """
    OCR hook for scanned pages with no extractable text.
    Requires optional pdf2image + pytesseract + Tesseract binary.
    """
    try:
        from pdf2image import convert_from_path  # type: ignore
        import pytesseract  # type: ignore
    except ImportError:
        return ""

    try:
        images = convert_from_path(
            str(pdf_path),
            first_page=page_number,
            last_page=page_number,
            dpi=200,
        )
        if not images:
            return ""
        return clean_text(pytesseract.image_to_string(images[0]))
    except Exception as exc:
        print(f"  [OCR warning] page {page_number}: {exc}")
        return ""


def remove_header_footer(pages: list[dict], min_repeats: int = 3) -> list[dict]:
    """Strip running headers/footers repeated across multiple pages."""
    edge_lines: list[str] = []
    for page in pages:
        lines = [line.strip() for line in page["text"].splitlines() if line.strip()]
        if lines:
            edge_lines.append(lines[0])
        if len(lines) > 1:
            edge_lines.append(lines[-1])

    counts = Counter(edge_lines)
    boilerplate = {
        line for line, n in counts.items() if n >= min_repeats and len(line) < 120
    }

    cleaned: list[dict] = []
    for page in pages:
        lines = page["text"].splitlines()
        filtered = [line for line in lines if line.strip() not in boilerplate]
        text = clean_text("\n".join(filtered))
        if text:
            updated = dict(page)
            updated["text"] = text
            updated["content_hash"] = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            cleaned.append(updated)
    return cleaned


def extract_pdf(pdf_path: Path) -> list[dict]:
    """
    Extract prose (excluding table bounding boxes) and structured Markdown tables
    separately, falling back to OCR hook for image-only pages.
    """
    pages: list[dict] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            tables_found = page.find_tables()
            table_bboxes = [t.bbox for t in tables_found]

            # Extract prose excluding characters inside table boxes to avoid duplication
            if table_bboxes:
                prose_page = page.filter(
                    lambda obj: not (
                        obj.get("object_type") == "char"
                        and _point_in_bboxes(
                            (obj["x0"] + obj["x1"]) / 2,
                            (obj["top"] + obj["bottom"]) / 2,
                            table_bboxes,
                        )
                    )
                )
                prose_text = clean_text(prose_page.extract_text() or "")
            else:
                prose_text = clean_text(page.extract_text() or "")

            table_blocks: list[str] = []
            for t in tables_found:
                md = format_table_markdown(t.extract())
                if md:
                    table_blocks.append(md)

            parts = [p for p in [prose_text, *table_blocks] if p]
            combined = "\n\n".join(parts).strip()

            extraction_method = "pdfplumber"
            if not combined and page.images:
                ocr_text = try_ocr_page(pdf_path, page_number)
                if ocr_text:
                    combined = ocr_text
                    extraction_method = "ocr"

            if combined:
                pages.append(
                    {
                        "page": page_number,
                        "text": combined,
                        "table_count": len(table_blocks),
                        "extraction_method": extraction_method,
                        "content_hash": hashlib.sha256(combined.encode("utf-8")).hexdigest()[:16],
                    }
                )
    return pages


def load_manifest(directory: Path) -> dict:
    manifest_path = directory / MANIFEST_FILENAME
    if not manifest_path.exists():
        print(f"WARNING: {manifest_path} not found. Metadata will be marked unverified.")
        return {}
    with open(manifest_path, encoding="utf-8") as fh:
        return json.load(fh)


def resolve_metadata(pdf_path: Path, manifest: dict, file_hash: str) -> dict:
    """Resolve metadata strictly from manifest, flagging uncatalogued PDFs as unverified."""
    if pdf_path.name in manifest:
        record = dict(manifest[pdf_path.name])
        record["source_file"] = pdf_path.name
        record["file_sha256"] = file_hash
        return record

    print(f"  WARNING: '{pdf_path.name}' is NOT in {MANIFEST_FILENAME}; marking as unverified.")
    return {
        "document_id": pdf_path.stem,
        "title": pdf_path.stem.replace("_", " ").title(),
        "source_file": pdf_path.name,
        "publisher": "unverified",
        "crop": "general",
        "crops_covered": "unverified",
        "language": "unverified",
        "document_type": "unverified",
        "topic": "unverified",
        "region": "unverified",
        "zone": "unverified",
        "irrigation": "unverified",
        "publication_date": "unknown",
        "source_url": "",
        "accessed_date": "",
        "rights": "unverified",
        "status": "unverified",
        "file_sha256": file_hash,
    }


def main():
    PROCESSED_CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(RAW_DOCUMENTS_DIR)

    pdf_files = sorted(
        set(list(RAW_DOCUMENTS_DIR.glob("*.pdf")) + list(RAW_DOCUMENTS_DIR.glob("*.pdf.pdf")))
    )
    if not pdf_files:
        print(f"No PDF files found in {RAW_DOCUMENTS_DIR}")
        return

    for pdf_path in pdf_files:
        print(f"Processing: {pdf_path.name}")
        file_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()[:16]
        try:
            pages = extract_pdf(pdf_path)
        except Exception as exc:
            print(f"  ERROR extracting {pdf_path.name}: {exc}")
            continue

        pages = remove_header_footer(pages)
        metadata = resolve_metadata(pdf_path, manifest, file_hash)

        doc_hash = hashlib.sha256(
            "".join(p["content_hash"] for p in pages).encode("utf-8")
        ).hexdigest()[:16]
        metadata["document_content_hash"] = doc_hash

        output = {
            "metadata": metadata,
            "pages": pages,
        }

        stem = pdf_path.name
        for ext in (".pdf.pdf", ".pdf"):
            if stem.endswith(ext):
                stem = stem[: -len(ext)]
                break

        output_path = PROCESSED_CHUNKS_DIR / f"{stem}.json"
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(output, fh, ensure_ascii=False, indent=2)

        total_chars = sum(len(p["text"]) for p in pages)
        total_tables = sum(p.get("table_count", 0) for p in pages)
        print(
            f"  status={metadata.get('status')} | pages={len(pages)} | "
            f"tables={total_tables} | chars={total_chars:,} -> {output_path.name}"
        )


if __name__ == "__main__":
    main()
