import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import pymupdf

from app.core.constants import DOCUMENT_REGISTRY
from app.utils.text_utils import sha256_file

logger = logging.getLogger(__name__)


@dataclass
class PageElement:
    """A contiguous text or table block extracted in vertical reading order."""

    element_type: str  # "text" or "table"
    content: str
    page_number: int
    y_top: float
    table_headers: List[str] = field(default_factory=list)
    table_rows: List[List[str]] = field(default_factory=list)


@dataclass
class ExtractedPage:
    page_number: int
    elements: List[PageElement]
    raw_text: str
    is_empty: bool = False


@dataclass
class RawDocument:
    source_document: str
    file_path: Path
    content_hash: str
    page_count: int
    document_title: str
    document_code: str
    effective_date: str
    issuing_authority: str
    classification: str
    document_category: str
    category_label: str
    pages: List[ExtractedPage]
    warnings: List[str] = field(default_factory=list)


HEADER_KEYWORDS = (
    "tenure", "rate", "bucket", "fee", "charge", "code", "id", "category",
    "service", "slab", "parameter", "scenario", "layer", "asset", "standard",
    "limit", "amount", "rule", "protocol", "metric", "sla", "balance", "card",
    "neo", "luxe", "metal", "tax", "waiver", "notes", "action", "frequency",
)


def _clean_cell(cell: Optional[str]) -> str:
    if cell is None:
        return ""
    return re.sub(r"\s+", " ", str(cell).replace("\n", " ")).strip()


def _looks_like_header_row(row: List[str]) -> bool:
    """Heuristic check for whether the first row of a table is a real column header."""
    non_empty = [c for c in row if c]
    if not non_empty:
        return False
    # Data rows commonly hold currency squares/symbols, numeric percentages, or codes.
    joined = " ".join(non_empty).lower()
    if any(ch in joined for ch in ("₹", "■", "%")):
        return False
    if re.search(r"\b(?:sav-ops|pay-err|cc-sec|met-pl|pl-micro|pl-core|pl-prime|pl-executive)-\d", joined):
        return False
    hits = sum(1 for cell in non_empty if any(kw in cell.lower() for kw in HEADER_KEYWORDS))
    return hits >= max(1, len(non_empty) // 2)


def _format_table_as_text(headers: List[str], rows: List[List[str]]) -> str:
    """Serialize a table into row-labeled lines so embeddings keep column context."""
    lines: List[str] = []
    if headers and any(headers):
        lines.append("Table Columns: " + " | ".join(h for h in headers if h))
    for row in rows:
        if not any(cell for cell in row):
            continue
        if headers and len(headers) == len(row):
            pairs = [
                f"{header}: {value}" if header else value
                for header, value in zip(headers, row)
                if value
            ]
            lines.append("ROW — " + " | ".join(pairs))
        else:
            lines.append("ROW — " + " | ".join(cell for cell in row if cell))
    return "\n".join(lines)


def _extract_header_metadata(first_page_text: str, filename: str) -> dict:
    """Read document title, code, effective date, authority, and category."""
    lines = [line.strip() for line in first_page_text.splitlines() if line.strip()]
    title_lines: List[str] = []
    meta = {
        "document_title": "",
        "document_code": "",
        "effective_date": "",
        "issuing_authority": "",
        "classification": "",
    }

    for line in lines:
        lower = line.lower()
        if lower.startswith("document code:"):
            meta["document_code"] = line.split(":", 1)[1].strip()
        elif lower.startswith("effective date:"):
            meta["effective_date"] = line.split(":", 1)[1].strip()
        elif lower.startswith("issuing authority:"):
            meta["issuing_authority"] = line.split(":", 1)[1].strip()
        elif lower.startswith("classification:"):
            meta["classification"] = line.split(":", 1)[1].strip()
        elif lower.startswith("table of contents") or lower.startswith("section 1"):
            break
        elif not meta["document_code"]:
            title_lines.append(line)

    registry = DOCUMENT_REGISTRY.get(filename, {})
    meta["document_title"] = " ".join(title_lines).strip() or registry.get(
        "short_title", filename
    )
    meta["document_category"] = registry.get("category", "general")
    meta["category_label"] = registry.get("category_label", "General Policy")
    return meta


def _point_inside_any_bbox(
    x_center: float, y_center: float, bboxes: List[Tuple[float, float, float, float]]
) -> bool:
    for x0, y0, x1, y1 in bboxes:
        if x0 - 2 <= x_center <= x1 + 2 and y0 - 2 <= y_center <= y1 + 2:
            return True
    return False


def _extract_page_elements(
    page: pymupdf.Page,
    page_number: int,
    carry_headers: Optional[List[str]],
) -> Tuple[List[PageElement], Optional[List[str]], List[str]]:
    """Extract text blocks and tables in reading order without duplicating table text."""
    warnings: List[str] = []
    table_bboxes: List[Tuple[float, float, float, float]] = []
    elements: List[PageElement] = []
    last_headers = carry_headers

    try:
        found_tables = page.find_tables()
        tables = list(found_tables.tables) if found_tables else []
    except Exception as exc:
        logger.warning("Table detection failed on page %d: %s", page_number, exc)
        warnings.append(f"Table detection fallback on page {page_number}: {exc}")
        tables = []

    for tbl in tables:
        raw_rows = tbl.extract() or []
        cleaned_rows = [[_clean_cell(c) for c in row] for row in raw_rows if any(_clean_cell(c) for c in row)]
        if not cleaned_rows:
            continue

        table_bboxes.append(tuple(tbl.bbox))
        first_row = cleaned_rows[0]
        if _looks_like_header_row(first_row):
            headers = first_row
            data_rows = cleaned_rows[1:]
            last_headers = headers
        elif last_headers and len(last_headers) == len(first_row):
            # Continuation of a multi-page table whose header appeared on the previous page.
            headers = last_headers
            data_rows = cleaned_rows
        else:
            headers = []
            data_rows = cleaned_rows

        # Skip pure header fragments left dangling at the very bottom of a page.
        if not data_rows and _looks_like_header_row(first_row):
            last_headers = first_row
            continue

        serialized = _format_table_as_text(headers, data_rows)
        elements.append(
            PageElement(
                element_type="table",
                content=serialized,
                page_number=page_number,
                y_top=float(tbl.bbox[1]),
                table_headers=headers,
                table_rows=data_rows,
            )
        )

    # Extract prose blocks outside table bounding boxes, ordered top-to-bottom.
    page_dict = page.get_text("dict")
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:  # text blocks only
            continue
        bbox = block.get("bbox", (0, 0, 0, 0))
        x_mid = (bbox[0] + bbox[2]) / 2.0
        y_mid = (bbox[1] + bbox[3]) / 2.0
        if table_bboxes and _point_inside_any_bbox(x_mid, y_mid, table_bboxes):
            continue

        lines_text: List[str] = []
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            line_str = "".join(span.get("text", "") for span in spans).strip()
            if line_str:
                lines_text.append(line_str)
        block_text = "\n".join(lines_text).strip()
        if not block_text:
            continue

        elements.append(
            PageElement(
                element_type="text",
                content=block_text,
                page_number=page_number,
                y_top=float(bbox[1]),
            )
        )

    elements.sort(key=lambda el: el.y_top)
    return elements, last_headers, warnings


def load_pdf(file_path: Path) -> RawDocument:
    """Load a single PDF page-by-page preserving tables and reading order."""
    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    content_hash = sha256_file(file_path)
    filename = file_path.name
    warnings: List[str] = []
    pages: List[ExtractedPage] = []
    carry_headers: Optional[List[str]] = None

    logger.info("Loading PDF: %s", filename)
    with pymupdf.open(str(file_path)) as doc:
        page_count = doc.page_count
        if page_count == 0:
            raise ValueError(f"PDF has zero pages: {filename}")

        first_page_text = doc[0].get_text("text") or ""
        meta = _extract_header_metadata(first_page_text, filename)

        for idx in range(page_count):
            page = doc[idx]
            page_num = idx + 1
            raw_text = (page.get_text("text") or "").strip()

            if len(raw_text) < 20:
                msg = f"{filename} page {page_num}: empty or very low text ({len(raw_text)} chars)."
                logger.warning(msg)
                warnings.append(msg)
                pages.append(
                    ExtractedPage(page_number=page_num, elements=[], raw_text=raw_text, is_empty=True)
                )
                continue

            elements, carry_headers, page_warnings = _extract_page_elements(
                page, page_num, carry_headers
            )
            warnings.extend(page_warnings)
            pages.append(
                ExtractedPage(page_number=page_num, elements=elements, raw_text=raw_text, is_empty=False)
            )

    logger.info(
        "Loaded %s (%d pages, category=%s, warnings=%d)",
        filename,
        page_count,
        meta["document_category"],
        len(warnings),
    )
    return RawDocument(
        source_document=filename,
        file_path=file_path,
        content_hash=content_hash,
        page_count=page_count,
        document_title=meta["document_title"],
        document_code=meta["document_code"],
        effective_date=meta["effective_date"],
        issuing_authority=meta["issuing_authority"],
        classification=meta["classification"],
        document_category=meta["document_category"],
        category_label=meta["category_label"],
        pages=pages,
        warnings=warnings,
    )


def load_all_pdfs(data_dir: Path) -> List[RawDocument]:
    """Load all PDF files in sorted order from data_dir."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    pdf_files = sorted(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {data_dir}")

    documents: List[RawDocument] = []
    for pdf_path in pdf_files:
        try:
            documents.append(load_pdf(pdf_path))
        except Exception as exc:
            logger.exception("Failed to ingest %s: %s", pdf_path.name, exc)
            raise
    return documents
