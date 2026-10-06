"""File validation: type/size/magic bytes checks per PRD §5.1 step 1."""
import hashlib
from pathlib import Path
from typing import Set

# Supported extensions
SUPPORTED_EXTENSIONS: Set[str] = {".pdf", ".docx", ".txt", ".md", ".png", ".jpg", ".jpeg"}

# Max file size: 50 MB
MAX_FILE_SIZE_BYTES: int = 50 * 1024 * 1024

# Magic bytes for format verification
_MAGIC_BYTES = {
    ".pdf": b"%PDF",
    ".docx": b"PK",  # ZIP container
    ".png": b"\x89PNG",
    ".jpg": b"\xff\xd8\xff",
    ".jpeg": b"\xff\xd8\xff",
}


class ValidationError(Exception):
    pass


def validate_file(file_path: Path) -> None:
    """Validate file exists, size, extension, and magic bytes. Raises ValidationError."""
    if not file_path.exists():
        raise ValidationError(f"File not found: {file_path}")

    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValidationError(f"Unsupported file type: {ext}")

    size = file_path.stat().st_size
    if size > MAX_FILE_SIZE_BYTES:
        raise ValidationError(f"File too large: {size} bytes (max {MAX_FILE_SIZE_BYTES})")
    if size == 0:
        raise ValidationError("File is empty")

    # Magic byte check for binary formats
    expected = _MAGIC_BYTES.get(ext)
    if expected:
        with open(file_path, "rb") as f:
            header = f.read(len(expected))
        if not header.startswith(expected):
            raise ValidationError(f"File content doesn't match {ext} format (bad magic bytes)")


def compute_file_hash(file_path: Path) -> str:
    """SHA-256 content hash for deduplication."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            h.update(block)
    return h.hexdigest()
