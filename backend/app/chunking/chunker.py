import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from app.preprocessing.cleaner import CleanedDocument
from app.utils.text_utils import sha256_text

logger = logging.getLogger(__name__)

SECTION_RE = re.compile(
    r"^Section\s+(\d+(?:\.\d+)?|[A-Z]+-EXT-\d+)\s*:\s*(.+)$",
    re.IGNORECASE,
)
SUBSECTION_RE = re.compile(r"^(\d+\.\d+)\s+([A-Z][^\n]{3,90})$")
FAQ_ITEM_RE = re.compile(r"^(Q\d{3})\s*:\s*(.+)$")

POLICY_CODE_RE = re.compile(
    r"\b(?:FB-[A-Z]{2,5}(?:-[A-Z0-9]{2,5}){1,4}|"
    r"(?:WLTH|PAY|CC|SAV|PL|SEC)-(?:POL|SOP|RULE|REG|OPS|ERR|SEC|VAL|AUD|BILL|REC|LOG|STD)-\d{3,4}|"
    r"MET-PL-\d{3,4}|REG-\d{4}|WLT-CAT-\d{2}|PL-MICRO|PL-CORE|PL-PRIME|PL-EXECUTIVE)\b"
)

# Normalizes incremented synthetic IDs so repeated template sections/FAQs collapse cleanly.
TEMPLATE_NOISE_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\((?:wealth product query|payment incident case|card operational case|operational inquiry|operational case|security case)\s+\d+\)", re.IGNORECASE), ""),
    (re.compile(r"clause\s+(?:wlth-pol|pay-sop|cc-rule|sav-rule|pl-reg|sec-pol)-\d+", re.IGNORECASE), "CLAUSE"),
    (re.compile(r"\b(?:wlth-sebi|pay-rec|cc-bill|sav-aud|pl-val|sec-log|reg)-\d+\b", re.IGNORECASE), "REF"),
    (re.compile(r"\b(?:wlt-cat|sav-cat|pl)-\d+\b", re.IGNORECASE), "TIER"),
    (re.compile(r"\bkyc-sec-dir-\d+\b", re.IGNORECASE), "DIR"),
    (re.compile(r"\bnode\s+\d+\b", re.IGNORECASE), "NODE"),
    (re.compile(r"\brisk level\s+\d+\b", re.IGNORECASE), "RISK"),
    (re.compile(r"\bfb-(?:wlth|pay-mec|cco|sav-ops|ops|sec-std|std-[a-z]+)-\d+\b", re.IGNORECASE), "STD"),
    (re.compile(r"\b(?:sav-ops|pay-err|cc-sec|met-pl)-\d+\b", re.IGNORECASE), "CODE"),
    (re.compile(r"\b(?:guideline|protocol|rule|clause|standard)\s+\d+\.\d+\b", re.IGNORECASE), "ITEM"),
    (re.compile(r"\bsection\s+\d+\s*:\s*", re.IGNORECASE), "SECTION "),
    (re.compile(r"\bsection\s+[a-z]+-ext-\d+\s*:\s*", re.IGNORECASE), "EXT "),
    (re.compile(r"\b(?:standards|protocols|guidelines|rules|clauses|protocol)\s+\d+\b", re.IGNORECASE), "STDNUM"),
    (re.compile(r"\bq\d{3}\s*:\s*", re.IGNORECASE), "Q:"),
    (re.compile(r"\s+"), " "),
]


@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    raw_text: str
    metadata: Dict[str, object]
    duplicate_count: int = 1
    policy_codes: List[str] = field(default_factory=list)


@dataclass
class _SectionBlock:
    section_title: str
    section_num: str
    page_start: int
    page_end: int
    is_table: bool
    content: str
    chunk_type: str


def _extract_policy_codes(text: str) -> List[str]:
    seen: List[str] = []
    for match in POLICY_CODE_RE.finditer(text):
        code = match.group(0)
        if code not in seen:
            seen.append(code)
    return seen


def _canonical_signature(doc_category: str, chunk_type: str, text: str) -> str:
    """Create a normalized fingerprint that detects repeated FAQ/template clauses."""
    norm = text.lower()
    for pattern, repl in TEMPLATE_NOISE_PATTERNS:
        norm = pattern.sub(repl, norm)
    norm = re.sub(r"[^a-z0-9₹%]+", " ", norm).strip()
    return f"{doc_category}|{chunk_type}|{norm}"


def _classify_section(section_title: str, content: str, is_table: bool) -> str:
    lower_title = section_title.lower()
    if "faq" in lower_title or FAQ_ITEM_RE.match(content.strip()):
        return "faq"
    if "exclusion" in lower_title or "prohibited" in lower_title or "unsupported" in lower_title:
        return "exclusion"
    if "ext-" in lower_title or "extended operational protocol" in lower_title:
        return "annexure"
    if any(
        phrase in lower_title
        for phrase in (
            "risk & asset management standards",
            "payment gateway mechanics",
            "credit card processing rules",
            "savings account telemetry",
            "operational procedures, underwriting rules",
            "information security architecture & telemetry",
        )
    ):
        return "operational_template"
    if is_table:
        return "table"
    return "policy"


def _split_text_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Split prose on line/sentence boundaries with overlap so conditions stay intact."""
    if len(text) <= chunk_size:
        return [text]

    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for line in lines:
        line_len = len(line)
        if current and current_len + line_len + 1 > chunk_size:
            chunks.append("\n".join(current))
            # Keep trailing lines up to chunk_overlap chars for continuity.
            overlap_lines: List[str] = []
            overlap_len = 0
            for prev_line in reversed(current):
                if overlap_len + len(prev_line) > chunk_overlap and overlap_lines:
                    break
                overlap_lines.insert(0, prev_line)
                overlap_len += len(prev_line) + 1
            current = overlap_lines
            current_len = sum(len(x) + 1 for x in current)

        if line_len > chunk_size:
            # Break very long single paragraphs on sentence boundaries.
            sentences = re.split(r"(?<=[.!?])\s+", line)
            for sent in sentences:
                if current and current_len + len(sent) + 1 > chunk_size:
                    chunks.append("\n".join(current))
                    tail = " ".join(current)[-chunk_overlap:] if chunk_overlap > 0 else ""
                    current = [tail.strip()] if tail.strip() else []
                    current_len = sum(len(x) + 1 for x in current)
                current.append(sent)
                current_len += len(sent) + 1
        else:
            current.append(line)
            current_len += line_len + 1

    if current:
        chunks.append("\n".join(current))
    return chunks


def _split_table_preserving_header(text: str, chunk_size: int) -> List[str]:
    """Split oversized tables into row batches, repeating the column header in each chunk."""
    if len(text) <= chunk_size:
        return [text]
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if not lines:
        return []
    header_line = lines[0] if lines[0].startswith("Table Columns:") else ""
    body_lines = lines[1:] if header_line else lines

    chunks: List[str] = []
    batch: List[str] = [header_line] if header_line else []
    batch_len = len(header_line)

    for row in body_lines:
        if len(batch) > (1 if header_line else 0) and batch_len + len(row) + 1 > chunk_size:
            chunks.append("\n".join(batch))
            batch = [header_line] if header_line else []
            batch_len = len(header_line)
        batch.append(row)
        batch_len += len(row) + 1

    if batch:
        chunks.append("\n".join(batch))
    return chunks


def _build_section_blocks(doc: CleanedDocument) -> List[_SectionBlock]:
    """Group cleaned elements into logical sections, subsections, FAQs, and tables."""
    blocks: List[_SectionBlock] = []
    current_section = "Overview"
    current_section_num = "0"
    current_lines: List[str] = []
    current_start = 1
    current_end = 1
    in_faq_section = False

    def flush_prose() -> None:
        nonlocal current_lines
        body = "\n".join(current_lines).strip()
        if body:
            c_type = _classify_section(current_section, body, is_table=False)
            blocks.append(
                _SectionBlock(
                    section_title=current_section,
                    section_num=current_section_num,
                    page_start=current_start,
                    page_end=current_end,
                    is_table=False,
                    content=body,
                    chunk_type=c_type,
                )
            )
        current_lines = []

    for element in doc.elements:
        if element.element_type == "table":
            flush_prose()
            c_type = _classify_section(current_section, element.content, is_table=True)
            blocks.append(
                _SectionBlock(
                    section_title=current_section,
                    section_num=current_section_num,
                    page_start=element.page_number,
                    page_end=element.page_number,
                    is_table=True,
                    content=element.content,
                    chunk_type=c_type,
                )
            )
            current_start = element.page_number
            current_end = element.page_number
            continue

        for line in element.content.split("\n"):
            line = line.strip()
            if not line:
                continue

            sec_match = SECTION_RE.match(line)
            if sec_match:
                flush_prose()
                current_section_num = sec_match.group(1)
                current_section = f"Section {current_section_num}: {sec_match.group(2).strip()}"
                in_faq_section = "faq" in current_section.lower()
                current_start = element.page_number
                current_end = element.page_number
                continue

            if in_faq_section:
                faq_match = FAQ_ITEM_RE.match(line)
                if faq_match:
                    flush_prose()
                    current_start = element.page_number
                    current_end = element.page_number
                    current_lines.append(line)
                    continue
            else:
                sub_match = SUBSECTION_RE.match(line)
                if sub_match:
                    flush_prose()
                    current_section_num = sub_match.group(1)
                    current_section = f"Section {sub_match.group(1)}: {sub_match.group(2).strip()}"
                    current_start = element.page_number
                    current_end = element.page_number
                    continue

            if not current_lines:
                current_start = element.page_number
            current_end = element.page_number
            current_lines.append(line)

    flush_prose()
    return blocks


def chunk_document(
    doc: CleanedDocument,
    chunk_size: int = 900,
    chunk_overlap: int = 120,
    deduplicate: bool = True,
) -> List[DocumentChunk]:
    """Chunk a CleanedDocument into section-aware chunks with metadata and optional dedup."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    blocks = _build_section_blocks(doc)
    raw_chunks: List[DocumentChunk] = []

    for idx, block in enumerate(blocks):
        if block.is_table:
            pieces = _split_table_preserving_header(block.content, max(chunk_size, 1000))
        elif block.chunk_type == "faq":
            # Keep FAQ question and answer together unless unexpectedly huge.
            pieces = (
                [block.content]
                if len(block.content) <= max(chunk_size, 1200)
                else _split_text_with_overlap(block.content, chunk_size, chunk_overlap)
            )
        else:
            pieces = _split_text_with_overlap(block.content, chunk_size, chunk_overlap)

        for piece_idx, piece in enumerate(pieces):
            piece_clean = piece.strip()
            if not piece_clean:
                continue

            header_prefix = f"[{doc.category_label} | {doc.source_document} | {block.section_title}]"
            contextual_text = f"{header_prefix}\n{piece_clean}"
            codes = _extract_policy_codes(piece_clean)
            primary_code = codes[0] if codes else doc.document_code

            faq_match = FAQ_ITEM_RE.match(piece_clean)
            faq_id = faq_match.group(1) if faq_match else ""

            chunk_hash = sha256_text(f"{doc.source_document}|{block.section_title}|{piece_clean}")
            chunk_id = f"{doc.source_document.replace('.pdf', '')}_c{idx:03d}_{piece_idx:02d}_{chunk_hash[:8]}"

            metadata: Dict[str, object] = {
                "source_document": doc.source_document,
                "document_title": doc.document_title,
                "document_code": doc.document_code,
                "document_category": doc.document_category,
                "category_label": doc.category_label,
                "effective_date": doc.effective_date,
                "page_number": int(block.page_start),
                "page_end": int(block.page_end),
                "section": block.section_title,
                "section_num": block.section_num,
                "policy_code": primary_code,
                "faq_id": faq_id,
                "chunk_type": block.chunk_type,
                "duplicate_count": 1,
                "content_hash": chunk_hash[:16],
                "doc_content_hash": doc.content_hash[:16],
            }

            raw_chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=contextual_text,
                    raw_text=piece_clean,
                    metadata=metadata,
                    duplicate_count=1,
                    policy_codes=codes,
                )
            )

    if not deduplicate:
        logger.info("Chunked %s (dedup=False): %d chunks", doc.source_document, len(raw_chunks))
        return raw_chunks

    # Canonical deduplication: retain the first occurrence while preserving clause code lineage.
    deduped: List[DocumentChunk] = []
    seen_map: Dict[str, DocumentChunk] = {}

    for chunk in raw_chunks:
        c_type = str(chunk.metadata["chunk_type"])
        if c_type in ("faq", "operational_template", "annexure"):
            sig = _canonical_signature(doc.document_category, c_type, chunk.raw_text)
        else:
            # Never collapse distinct core policy clauses or fee tables unless text is identical.
            collapsed = re.sub(r"\s+", " ", chunk.raw_text.lower()).strip()
            sig = f"{doc.document_category}|exact|{collapsed}"

        existing = seen_map.get(sig)
        if existing is not None:
            existing.duplicate_count += 1
            existing.metadata["duplicate_count"] = existing.duplicate_count
            for code in chunk.policy_codes:
                if code not in existing.policy_codes and len(existing.policy_codes) < 12:
                    existing.policy_codes.append(code)
            existing.metadata["related_codes"] = ", ".join(existing.policy_codes[:8])
            continue

        chunk.metadata["related_codes"] = ", ".join(chunk.policy_codes[:8])
        seen_map[sig] = chunk
        deduped.append(chunk)

    logger.info(
        "Chunked %s (dedup=True): %d -> %d canonical chunks (collapsed %d repeated entries)",
        doc.source_document,
        len(raw_chunks),
        len(deduped),
        len(raw_chunks) - len(deduped),
    )
    return deduped
