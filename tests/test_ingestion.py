"""Phase 1 ingestion pipeline tests — validators, parsers, quality, chunker, and full pipeline."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from app.ingestion.parsers import ParsedPage, ParseResult, parse_text
from app.ingestion.quality import score_parse_quality
from app.ingestion.chunker import chunk_pages, Chunk
from app.ingestion.validators import validate_file, compute_file_hash, ValidationError
from app.ingestion.pipeline import ingest_document


def test_validate_file_rejects_unsupported():
    with tempfile.NamedTemporaryFile(suffix=".exe", delete=False) as f:
        f.write(b"not a real file")
        path = Path(f.name)
    try:
        validate_file(path)
        assert False, "Should have raised ValidationError"
    except ValidationError as e:
        assert "Unsupported" in str(e)
    finally:
        path.unlink(missing_ok=True)


def test_validate_file_rejects_empty():
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
        path = Path(f.name)
    try:
        validate_file(path)
        assert False, "Should have raised ValidationError"
    except ValidationError as e:
        assert "empty" in str(e).lower()
    finally:
        path.unlink(missing_ok=True)


def test_file_hash_deterministic():
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="w") as f:
        f.write("hello world")
        path = Path(f.name)
    try:
        h1 = compute_file_hash(path)
        h2 = compute_file_hash(path)
        assert h1 == h2
        assert len(h1) == 64  # SHA-256 hex
    finally:
        path.unlink(missing_ok=True)


def test_parse_text_plain():
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="w", encoding="utf-8") as f:
        f.write("This is a plain text document.\nWith multiple lines.\n")
        path = Path(f.name)
    try:
        result = parse_text(path)
        assert result.page_count == 1
        assert "plain text" in result.pages[0].text
    finally:
        path.unlink(missing_ok=True)


def test_parse_text_markdown_heading():
    with tempfile.NamedTemporaryFile(suffix=".md", delete=False, mode="w", encoding="utf-8") as f:
        f.write("# My Title\n\nSome content here.\n")
        path = Path(f.name)
    try:
        result = parse_text(path)
        assert result.pages[0].section_heading == "My Title"
    finally:
        path.unlink(missing_ok=True)


def test_quality_scoring_good_doc():
    pages = [
        ParsedPage(page_number=1, text="This is a well-formatted page with enough content to score well. " * 20),
        ParsedPage(page_number=2, text="Another page with good readable content and proper words. " * 20),
    ]
    report = score_parse_quality(pages)
    assert report.score > 0.7
    assert not report.is_low_quality
    assert report.chars_per_page > 100


def test_quality_scoring_garbage():
    pages = [ParsedPage(page_number=1, text="\x00\x01\x02\x03" * 100)]
    report = score_parse_quality(pages)
    assert report.is_low_quality
    assert report.garbage_ratio > 0.3


def test_quality_scoring_empty():
    report = score_parse_quality([])
    assert report.score == 0.0
    assert report.is_low_quality


def test_chunker_basic():
    pages = [
        ParsedPage(page_number=1, text="word " * 500, section_heading="Intro"),
    ]
    chunks = chunk_pages(pages, min_tokens=300, max_tokens=600, overlap_tokens=50)
    assert len(chunks) >= 1
    assert all(isinstance(c, Chunk) for c in chunks)
    assert chunks[0].section_heading == "Intro"
    assert chunks[0].page_start == 1


def test_chunker_section_boundaries():
    pages = [
        ParsedPage(page_number=1, text="alpha " * 100, section_heading="Section A"),
        ParsedPage(page_number=2, text="beta " * 100, section_heading="Section B"),
    ]
    chunks = chunk_pages(pages, min_tokens=50, max_tokens=150, overlap_tokens=10)
    headings = {c.section_heading for c in chunks}
    assert "Section A" in headings
    assert "Section B" in headings


def test_chunker_preserves_page_range():
    pages = [
        ParsedPage(page_number=3, text="word " * 400, section_heading="Ch1"),
        ParsedPage(page_number=4, text="more " * 400, section_heading="Ch1"),
    ]
    chunks = chunk_pages(pages, min_tokens=300, max_tokens=600, overlap_tokens=50)
    assert chunks[0].page_start == 3
    # Last chunk should reach page 4
    assert any(c.page_end == 4 for c in chunks)


def test_chunker_empty():
    assert chunk_pages([]) == []


def test_full_pipeline_txt():
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="w", encoding="utf-8") as f:
        f.write("# Biology 101\n\n" + "Cell division is a fundamental process. " * 100)
        path = Path(f.name)
    try:
        result = ingest_document(path)
        assert len(result.file_hash) == 64
        assert result.parse_result.page_count == 1
        assert result.quality.score > 0.5
        assert len(result.chunks) >= 1
        assert result.chunks[0].section_heading == "Biology 101"
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{passed}/{len(tests)} tests passed.")
    if passed < len(tests):
        sys.exit(1)
