import hashlib
import re
from pathlib import Path
from typing import List

TOKEN_RE = re.compile(r"[a-z0-9₹%.\-]+", re.IGNORECASE)

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "for", "on", "with", "at", "by", "from", "as", "into",
    "and", "or", "if", "then", "than", "that", "this", "these", "those",
    "i", "my", "me", "we", "our", "you", "your", "it", "its", "their", "they",
    "can", "could", "will", "would", "shall", "should", "do", "does", "did",
    "have", "has", "had", "what", "when", "where", "which", "who", "how",
    "there", "any", "about", "get", "much", "many", "tell", "give", "please",
}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize text for BM25 while preserving numbers, codes, and INR symbols."""
    raw_tokens = TOKEN_RE.findall(text.lower())
    tokens: List[str] = []
    for tok in raw_tokens:
        cleaned = tok.strip(".-")
        if not cleaned or cleaned in STOPWORDS:
            continue
        tokens.append(cleaned)
        # Split hyphenated policy/error codes like "fb-pol-pl-2026-v4" so partial matches work.
        if "-" in cleaned and len(cleaned) > 3:
            for part in cleaned.split("-"):
                if part and part not in STOPWORDS:
                    tokens.append(part)
    return tokens


def extract_numbers_and_units(text: str) -> List[str]:
    """Extract normalized financial figures, percentages, and SLA codes for eval checks."""
    pattern = re.compile(
        r"(?:₹\s?\d[\d,]*(?:\.\d+)?(?:\s?[lL](?:akhs?)?)?|\d+(?:\.\d+)?\s?%|T\s?\+\s?\d+)"
    )
    return [re.sub(r"\s+", "", m.group(0)).lower() for m in pattern.finditer(text)]
