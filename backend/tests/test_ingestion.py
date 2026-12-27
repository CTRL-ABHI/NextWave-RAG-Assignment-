from pathlib import Path

import pytest

from app.chunking.chunker import chunk_document
from app.ingestion.pdf_loader import load_all_pdfs
from app.preprocessing.cleaner import preprocess_document, repair_currency_and_markdown

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@pytest.fixture(scope="module")
def loaded_docs():
    return {doc.source_document: doc for doc in load_all_pdfs(DATA_DIR)}


def test_repair_currency_and_markdown():
    raw = "Minimum deposit of \u25a01,000, cap I50,00,000, API2 unchanged, and **0.50% p.a.** via `support@finbase.com`."
    cleaned, count = repair_currency_and_markdown(raw)
    assert count == 2
    assert "₹1,000" in cleaned
    assert "₹50,00,000" in cleaned
    assert "API2" in cleaned
    assert "0.50% p.a." in cleaned
    assert "**" not in cleaned
    assert "`" not in cleaned


def test_repair_currency_preserves_bullets():
    raw = "\u25a0 Bullet text not a number, \u25a05,000 is INR."
    cleaned, count = repair_currency_and_markdown(raw)
    assert count == 1
    assert cleaned.startswith("\u25a0 Bullet text")
    assert "₹5,000" in cleaned


def test_load_all_six_pdfs(loaded_docs):
    assert sorted(loaded_docs.keys()) == [f"sample_{i}.pdf" for i in range(1, 7)]
    for doc in loaded_docs.values():
        assert doc.page_count >= 25
        assert doc.effective_date == "October 1, 2026"
        assert doc.document_code.startswith("FB-")
        assert all(not p.is_empty for p in doc.pages)


def test_preprocessing_preserves_financial_figures_and_flags_typos(loaded_docs):
    clean_s1 = preprocess_document(loaded_docs["sample_1.pdf"])
    joined_s1 = "\n".join(e.content for e in clean_s1.elements)
    assert "₹1,000" in joined_s1
    assert "₹50,00,000" in joined_s1
    assert "7.50% p.a." in joined_s1
    assert "8.00% p.a." in joined_s1
    assert "1.00%" in joined_s1
    assert clean_s1.rupee_glyphs_repaired > 100
    assert any("21" in note for note in clean_s1.data_quality_notes)

    clean_s4 = preprocess_document(loaded_docs["sample_4.pdf"])
    assert any("₹5,00,0" in note for note in clean_s4.data_quality_notes)

    clean_s5 = preprocess_document(loaded_docs["sample_5.pdf"])
    joined_s5 = "\n".join(e.content for e in clean_s5.elements)
    assert "3.0%" in joined_s5 or "3%" in joined_s5
    assert "1.5%" in joined_s5
    assert "₹15,000" in joined_s5
    assert any("₹1,00,0" in note for note in clean_s5.data_quality_notes)


def test_table_rows_preserve_column_labels(loaded_docs):
    clean_s1 = preprocess_document(loaded_docs["sample_1.pdf"])
    tables = [e.content for e in clean_s1.elements if e.element_type == "table"]
    assert tables
    assert any("7.50% p.a." in t and "8.00% p.a." in t and "Tenure Bucket:" in t for t in tables)

    clean_s3 = preprocess_document(loaded_docs["sample_3.pdf"])
    s3_tables = [e.content for e in clean_s3.elements if e.element_type == "table"]
    assert any("FinBase Luxe" in t and "1.50%" in t and "FinBase Metal" in t for t in s3_tables)


def test_canonical_deduplication_collapses_repeated_faqs_and_preserves_metadata(loaded_docs):
    clean_s5 = preprocess_document(loaded_docs["sample_5.pdf"])
    naive_chunks = chunk_document(clean_s5, chunk_size=900, chunk_overlap=120, deduplicate=False)
    dedup_chunks = chunk_document(clean_s5, chunk_size=900, chunk_overlap=120, deduplicate=True)

    assert len(dedup_chunks) < len(naive_chunks) / 2
    faq_chunks = [c for c in dedup_chunks if c.metadata["chunk_type"] == "faq"]
    assert len(faq_chunks) == 10  # Exactly 10 unique FAQs cycled 10 times in sample_5.pdf
    assert all(c.duplicate_count == 10 for c in faq_chunks)

    for c in dedup_chunks:
        assert c.metadata["source_document"] == "sample_5.pdf"
        assert c.metadata["document_category"] == "personal_loans"
        assert c.metadata["effective_date"] == "October 1, 2026"
        assert int(c.metadata["page_number"]) >= 1
        assert c.metadata["section"]
