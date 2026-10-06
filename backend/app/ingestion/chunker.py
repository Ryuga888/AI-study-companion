from typing import List, Optional
from pydantic import BaseModel
from app.ingestion.parsers import ParsedPage


class Chunk(BaseModel):
    text: str
    token_count: int
    page_start: int
    page_end: int
    section_heading: Optional[str]
    chunk_index: int


def chunk_pages(
    pages: List[ParsedPage],
    min_tokens: int = 300,
    max_tokens: int = 600,
    overlap_tokens: int = 50
) -> List[Chunk]:
    """
    Split pages into chunks.
    Strategy: first split by section boundaries (heading changes).
    Then within each section, split into token-sized chunks.
    """
    # ponytail: word count ≈ token count; upgrade to tiktoken if precision needed later.
    if not pages:
        return []
    
    chunks = []
    chunk_index = 0
    
    # 1. Group pages into sections
    sections = []
    current_heading = pages[0].section_heading
    current_pages = []
    
    for page in pages:
        # Start a new section if heading changes and is not None
        if page.section_heading != current_heading and page.section_heading is not None:
            if current_pages:
                sections.append((current_heading, current_pages))
            current_heading = page.section_heading
            current_pages = [page]
        else:
            current_pages.append(page)
            
    if current_pages:
        sections.append((current_heading, current_pages))
        
    # 2. Chunk each section
    for heading, sec_pages in sections:
        # Flatten into words while preserving page numbers
        words_with_pages = []
        for p in sec_pages:
            words = p.text.split()
            for w in words:
                words_with_pages.append((w, p.page_number))
                
        i = 0
        while i < len(words_with_pages):
            chunk_words_with_pages = words_with_pages[i : i + max_tokens]
            
            if not chunk_words_with_pages:
                break
                
            chunk_text = " ".join(w for w, p in chunk_words_with_pages)
            token_count = len(chunk_words_with_pages)
            page_start = chunk_words_with_pages[0][1]
            page_end = chunk_words_with_pages[-1][1]
            
            chunks.append(Chunk(
                text=chunk_text,
                token_count=token_count,
                page_start=page_start,
                page_end=page_end,
                section_heading=heading,
                chunk_index=chunk_index
            ))
            chunk_index += 1
            
            # Step forward by max_tokens minus overlap to create the sliding window
            step = max_tokens - overlap_tokens
            if step <= 0:
                step = max_tokens  # Fallback to avoid infinite loop if overlap is too large
            i += step
            
    return chunks

if __name__ == "__main__":
    # Minimal self-check test
    test_pages = [
        ParsedPage(page_number=1, text="Word " * 400, section_heading="Introduction"),
        ParsedPage(page_number=2, text="Test " * 300, section_heading="Introduction"),
        ParsedPage(page_number=3, text="Hello " * 500, section_heading="Body"),
    ]
    
    res = chunk_pages(test_pages, min_tokens=300, max_tokens=600, overlap_tokens=50)
    print(f"Generated {len(res)} chunks.")
    for c in res:
        print(f"Chunk {c.chunk_index}: Pages {c.page_start}-{c.page_end}, {c.token_count} tokens, Heading: {c.section_heading}")
        
    # Validations
    assert res[0].token_count == 600
    assert res[1].token_count == 150
    assert res[0].section_heading == "Introduction"
    assert res[1].section_heading == "Introduction"
    assert res[2].token_count == 500
    assert res[2].section_heading == "Body"
    
    print("All tests passed!")
