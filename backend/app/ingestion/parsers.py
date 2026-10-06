from pathlib import Path
from typing import List, Optional, Dict, Any
from pydantic import BaseModel
import pymupdf  # PyMuPDF
import docx  # python-docx

class ParsedPage(BaseModel):
    page_number: int
    text: str
    section_heading: Optional[str] = None

class ParseResult(BaseModel):
    pages: List[ParsedPage]
    page_count: int
    metadata: Dict[str, Any]

def parse_pdf(file_path: Path) -> ParseResult:
    """Extract text from PDF using PyMuPDF, identifying headings by largest font."""
    # ponytail: simple font size check for headings, ignoring complex layouts for now.
    doc = pymupdf.open(str(file_path))
    pages = []
    
    metadata = {
        "title": doc.metadata.get("title", ""),
        "author": doc.metadata.get("author", "")
    }

    for i, page in enumerate(doc):
        blocks = page.get_text("dict").get("blocks", [])
        largest_size = 0.0
        heading_text = None
        
        # Extract full page text
        text = page.get_text()
        
        # Find largest text span for heading
        for b in blocks:
            if b.get("type") == 0:  # text block
                for line in b.get("lines", []):
                    for span in line.get("spans", []):
                        if span["size"] > largest_size:
                            largest_size = span["size"]
                            heading_text = span["text"].strip()
                            
        # ponytail: might want to refine this to only keep sizes significantly larger than base font.
        pages.append(ParsedPage(
            page_number=i + 1,
            text=text,
            section_heading=heading_text if heading_text else None
        ))
        
    return ParseResult(pages=pages, page_count=len(pages), metadata=metadata)

def parse_docx(file_path: Path) -> ParseResult:
    """Extract text from DOCX, using heading boundaries as pages."""
    # ponytail: docx has no real pages, so we use headings as page breaks
    doc = docx.Document(str(file_path))
    pages = []
    current_text = []
    current_heading = None
    page_number = 1
    
    metadata = {
        "title": doc.core_properties.title or "",
        "author": doc.core_properties.author or ""
    }

    for para in doc.paragraphs:
        style_name = para.style.name if para.style else ""
        if style_name.startswith("Heading"):
            if current_text:
                pages.append(ParsedPage(
                    page_number=page_number,
                    text="\n".join(current_text),
                    section_heading=current_heading
                ))
                page_number += 1
                current_text = []
            current_heading = para.text
        
        if para.text.strip():
            current_text.append(para.text)
            
    # Add final page
    if current_text or not pages:
        pages.append(ParsedPage(
            page_number=page_number,
            text="\n".join(current_text),
            section_heading=current_heading
        ))
        
    return ParseResult(pages=pages, page_count=len(pages), metadata=metadata)

def parse_text(file_path: Path) -> ParseResult:
    """Extract text from TXT or MD, treating it as a single page."""
    # stdlib only for text/md
    content = file_path.read_text(encoding="utf-8")
    
    # Simple markdown heading detection for the whole document
    # ponytail: treating whole file as one page.
    lines = content.splitlines()
    heading = None
    for line in lines:
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
            break
            
    pages = [ParsedPage(
        page_number=1,
        text=content,
        section_heading=heading
    )]
    
    metadata = {"filename": file_path.name}
    
    return ParseResult(pages=pages, page_count=1, metadata=metadata)

def parse_document(file_path: Path) -> ParseResult:
    """Dispatcher to route to correct parser based on file extension."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return parse_pdf(file_path)
    elif ext == ".docx":
        return parse_docx(file_path)
    elif ext in [".txt", ".md"]:
        return parse_text(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}")
