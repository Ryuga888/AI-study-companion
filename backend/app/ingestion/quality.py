import string
from typing import List
from pydantic import BaseModel
from app.ingestion.parsers import ParsedPage

class QualityReport(BaseModel):
    score: float
    chars_per_page: float
    garbage_ratio: float
    avg_word_length: float
    is_low_quality: bool
    warnings: List[str]

def score_parse_quality(pages: List[ParsedPage]) -> QualityReport:
    """Score the quality of parsed text based on simple heuristics."""
    if not pages:
        return QualityReport(
            score=0.0,
            chars_per_page=0.0,
            garbage_ratio=0.0,
            avg_word_length=0.0,
            is_low_quality=True,
            warnings=["No pages provided"]
        )

    total_chars = 0
    total_garbage = 0
    total_words = 0
    total_word_chars = 0

    valid_whitespace = set('\n\r\t')

    for page in pages:
        text = page.text
        if not text:
            continue
        
        total_chars += len(text)
        # Count as garbage if it's not printable and not a valid whitespace
        # (str.isprintable() returns True for normal chars, False for control chars)
        # Also could check if it's in string.printable for basic ASCII but isprintable handles unicode.
        total_garbage += sum(1 for c in text if not (c.isprintable() or c in valid_whitespace))
        
        words = text.split()
        total_words += len(words)
        total_word_chars += sum(len(w) for w in words)

    if total_chars == 0:
        return QualityReport(
            score=0.0,
            chars_per_page=0.0,
            garbage_ratio=0.0,
            avg_word_length=0.0,
            is_low_quality=True,
            warnings=["Empty document"]
        )

    chars_per_page = total_chars / len(pages)
    garbage_ratio = total_garbage / total_chars
    avg_word_length = total_word_chars / total_words if total_words > 0 else 0.0
    
    score = 1.0
    warnings = []
    
    if chars_per_page < 100:
        score -= 0.3
        warnings.append("Low characters per page (possible scan/image)")
    elif chars_per_page < 500:
        score -= 0.1
        
    if garbage_ratio > 0.3:
        score -= 0.5
        warnings.append("High garbage character ratio (encoding issues)")
    elif garbage_ratio > 0.1:
        score -= 0.2
        warnings.append("Moderate garbage character ratio")
        
    if avg_word_length < 2:
        score -= 0.4
        warnings.append("Unusually short average word length")
    elif avg_word_length > 20:
        score -= 0.4
        warnings.append("Unusually long average word length")
        
    score = max(0.0, min(1.0, score))
    is_low_quality = score < 0.5
    
    return QualityReport(
        score=score,
        chars_per_page=chars_per_page,
        garbage_ratio=garbage_ratio,
        avg_word_length=avg_word_length,
        is_low_quality=is_low_quality,
        warnings=warnings
    )

if __name__ == '__main__':
    # ponytail: minimal self-check test
    class MockParsedPage:
        def __init__(self, text):
            self.text = text
            self.page_number = 1
            self.section_heading = None

    pages = [MockParsedPage("This is a simple test document.")]
    report = score_parse_quality(pages)
    print("Good doc:", report)
    
    pages = [MockParsedPage("A \x00\x01\x02"*50)]
    report = score_parse_quality(pages)
    print("Bad doc:", report)
