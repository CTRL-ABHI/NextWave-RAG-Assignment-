import logging
import re
from dataclasses import dataclass, field
from typing import List, Set, Tuple

from app.ingestion.pdf_loader import RawDocument

logger = logging.getLogger(__name__)

# Matches broken INR currency glyph extractions directly before digits:
# - PyMuPDF maps this PDF font's missing ₹ glyph (visually a black square ■) to ASCII 'I' (0x49).
# - Other extractors emit ■ (U+25A0) or replacement char (\ufffd).
# Using (?<![A-Za-z]) prevents altering alphanumeric identifiers like API2 or EMI1.
MISSING_RUPEE_RE = re.compile(r"(?:[\u25a0\ufffd]\s?|(?<![A-Za-z])I)(?=\d)")

MARKDOWN_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
INLINE_CODE_RE = re.compile(r"`([^`]+)`")
TOC_LINK_RE = re.compile(r"^[•\-*]?\s*\[([^\]]+)\]\(#section-(\d+)\)\s*$")
SECTION_HEADER_RE = re.compile(
    r"^Section\s+(\d+(?:\.\d+)?|[A-Z]+-EXT-\d+)\s*:\s*(.+)$",
    re.IGNORECASE,
)
MALFORMED_INR_RE = re.compile(r"₹\d,\d{2},\d(?!\d)")

NEW_LINE_START_RE = re.compile(
    r"^(?:•|\-|\*|\d+\.\s|\d+\.\d+\s|Section\s+|Q\d{3}\s*:|ROW\s+—|Table\s+Columns:|"
    r"Standard\s+[A-Z]|Document\s+Code:|Effective\s+Date:|Issuing\s+Authority:|Classification:)"
)

STANDALONE_PAGE_NUM_RE = re.compile(r"^(?:page\s*)?\d+\s*(?:/\s*\d+)?$", re.IGNORECASE)


@dataclass
class CleanedElement:
    element_type: str  # "text" or "table"
    content: str
    page_number: int


@dataclass
class CleanedDocument:
    source_document: str
    content_hash: str
    page_count: int
    document_title: str
    document_code: str
    effective_date: str
    issuing_authority: str
    document_category: str
    category_label: str
    elements: List[CleanedElement]
    toc_entries: List[str] = field(default_factory=list)
    rupee_glyphs_repaired: int = 0
    data_quality_notes: List[str] = field(default_factory=list)


def repair_currency_and_markdown(text: str) -> Tuple[str, int]:
    """Repair missing INR glyphs (■ -> ₹) before digits and strip literal markdown markers."""
    repaired_text, rupee_count = MISSING_RUPEE_RE.subn("₹", text)
    repaired_text = MARKDOWN_BOLD_RE.sub(r"\1", repaired_text)
    repaired_text = INLINE_CODE_RE.sub(r"\1", repaired_text)
    return repaired_text, rupee_count


def _normalize_whitespace_and_lines(text: str, is_table: bool = False) -> str:
    """Clean whitespace and rejoin wrapped prose lines without flattening structure."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    raw_lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    lines = [ln for ln in raw_lines if ln and not STANDALONE_PAGE_NUM_RE.match(ln)]

    if not lines:
        return ""

    if is_table:
        return "\n".join(lines)

    merged: List[str] = []
    for line in lines:
        if not merged or NEW_LINE_START_RE.match(line):
            merged.append(line)
            continue

        prev = merged[-1]
        # Keep headings, table markers, and completed sentences on separate lines.
        if (
            SECTION_HEADER_RE.match(prev)
            or re.match(r"^\d+\.\d+\s+[A-Z]", prev)
            or prev.endswith(":")
            or (prev.endswith(".") and re.match(r"^[A-Z]", line) and len(prev) < 95)
        ):
            merged.append(line)
        elif prev.endswith("-") and line[:1].islower():
            merged[-1] = prev[:-1] + line
        else:
            merged[-1] = f"{prev} {line}"

    return "\n".join(merged)


def _is_document_preamble_line(line: str, raw_doc: RawDocument) -> bool:
    """Identify top-of-page-1 metadata header lines already captured in document metadata."""
    lower = line.lower()
    if lower in ("table of contents",):
        return True
    if any(
        lower.startswith(prefix)
        for prefix in ("document code:", "effective date:", "issuing authority:", "classification:")
    ):
        return True
    if raw_doc.document_title and line.strip() == raw_doc.document_title.strip():
        return True
    return False


def preprocess_document(raw_doc: RawDocument) -> CleanedDocument:
    """Clean a RawDocument while preserving financial figures, policy codes, and tables."""
    cleaned_elements: List[CleanedElement] = []
    toc_entries: List[str] = []
    toc_section_nums: List[str] = []
    body_section_nums: Set[str] = set()
    data_quality_notes: List[str] = list(raw_doc.warnings)
    malformed_amounts: Set[str] = set()
    total_rupee_repairs = 0

    for page in raw_doc.pages:
        if page.is_empty:
            continue
        for element in page.elements:
            text, repairs = repair_currency_and_markdown(element.content)
            total_rupee_repairs += repairs

            is_table = element.element_type == "table"
            normalized = _normalize_whitespace_and_lines(text, is_table=is_table)
            if not normalized:
                continue

            if not is_table:
                kept_lines: List[str] = []
                for line in normalized.split("\n"):
                    toc_match = TOC_LINK_RE.match(line)
                    if toc_match:
                        toc_entries.append(toc_match.group(1).strip())
                        toc_section_nums.append(toc_match.group(2))
                        continue
                    if page.page_number == 1 and _is_document_preamble_line(line, raw_doc):
                        continue
                    if line.lower().startswith("finbase ") and page.page_number == 1:
                        # Skip multi-line title remnants preceding Section 1.
                        if not body_section_nums and not SECTION_HEADER_RE.match(line) and "offers" not in line.lower() and "issues" not in line.lower() and "operates" not in line.lower():
                            continue
                    sec_match = SECTION_HEADER_RE.match(line)
                    if sec_match:
                        body_section_nums.add(sec_match.group(1).split(".")[0])
                    kept_lines.append(line)
                normalized = "\n".join(kept_lines).strip()
                if not normalized:
                    continue

            for bad_match in MALFORMED_INR_RE.finditer(normalized):
                malformed_amounts.add(bad_match.group(0))

            cleaned_elements.append(
                CleanedElement(
                    element_type=element.element_type,
                    content=normalized,
                    page_number=page.page_number,
                )
            )

    if total_rupee_repairs:
        data_quality_notes.append(
            f"Repaired {total_rupee_repairs} missing-glyph INR currency prefixes (I/■ -> ₹)."
        )

    missing_sections = sorted(
        {num for num in toc_section_nums if num not in body_section_nums},
        key=lambda x: int(x) if x.isdigit() else 999,
    )
    if missing_sections:
        data_quality_notes.append(
            f"TOC lists Section(s) {', '.join(missing_sections)} not present as body headings."
        )

    for amt in sorted(malformed_amounts):
        data_quality_notes.append(
            f"Source figure '{amt}' has unusual Indian comma grouping; preserved verbatim without modification."
        )

    logger.info(
        "Preprocessed %s: %d elements, %d INR glyphs repaired, %d notes",
        raw_doc.source_document,
        len(cleaned_elements),
        total_rupee_repairs,
        len(data_quality_notes),
    )

    return CleanedDocument(
        source_document=raw_doc.source_document,
        content_hash=raw_doc.content_hash,
        page_count=raw_doc.page_count,
        document_title=raw_doc.document_title,
        document_code=raw_doc.document_code,
        effective_date=raw_doc.effective_date,
        issuing_authority=raw_doc.issuing_authority,
        document_category=raw_doc.document_category,
        category_label=raw_doc.category_label,
        elements=cleaned_elements,
        toc_entries=toc_entries,
        rupee_glyphs_repaired=total_rupee_repairs,
        data_quality_notes=data_quality_notes,
    )
