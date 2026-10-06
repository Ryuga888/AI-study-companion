"""Ingestion pipeline orchestrator: validate → parse → score quality → chunk.

Ties together all Phase 1 modules into a single pipeline call per PRD §5.1.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List

from app.ingestion.parsers import ParseResult, parse_document
from app.ingestion.quality import QualityReport, score_parse_quality
from app.ingestion.chunker import Chunk, chunk_pages
from app.ingestion.validators import validate_file, compute_file_hash, ValidationError


@dataclass
class IngestionResult:
    file_hash: str
    parse_result: ParseResult
    quality: QualityReport
    chunks: List[Chunk]


def ingest_document(file_path: Path) -> IngestionResult:
    """
    Full ingestion pipeline for a single document.

    Steps (PRD §5.1):
    1. Validate type/size/magic bytes
    2. Hash for deduplication
    3. Parse → text with page/section metadata
    4. Score parse quality
    5. Chunk: structure-aware, 300–600 tokens, overlap
    """
    # Step 1: validate
    validate_file(file_path)

    # Step 2: hash
    file_hash = compute_file_hash(file_path)

    # Step 3: parse
    parse_result = parse_document(file_path)

    # Step 4: quality score
    quality = score_parse_quality(parse_result.pages)

    # Step 5: chunk
    chunks = chunk_pages(parse_result.pages)

    return IngestionResult(
        file_hash=file_hash,
        parse_result=parse_result,
        quality=quality,
        chunks=chunks,
    )
