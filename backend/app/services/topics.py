import asyncio
from concurrent.futures import ThreadPoolExecutor
import re
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

import numpy as np
from pydantic import BaseModel

from app.models.schemas import TopicResponse, TopicSource


class _ExtractedTopicItem(BaseModel):
    title: str
    weight: float = 1.0
    parent_index: Optional[int] = None


class _ExtractedTopicList(BaseModel):
    topics: List[_ExtractedTopicItem]


def _run_coro_sync(coro: Any) -> Any:
    """Run an async coroutine from sync code whether or not an event loop is active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _is_llm_usable(llm_client: Any) -> bool:
    if llm_client is None or not hasattr(llm_client, "generate_structured"):
        return False
    if hasattr(llm_client, "is_configured") and not llm_client.is_configured:
        return False
    return True


_SKIP_TITLES = {
    "syllabus",
    "course syllabus",
    "course outline",
    "table of contents",
    "schedule",
    "course schedule",
}

_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")
_UNIT_LINE_RE = re.compile(
    r"^(?:unit|chapter|module|week|part|section|topic)\s+\d+(?:\.\d+)*\s*[:.\-\s]\s*(.+)$",
    re.IGNORECASE,
)
_SUBNUM_RE = re.compile(r"^(\d+\.\d+(?:\.\d+)*)\.?\s+(.+)$")
_TOPNUM_RE = re.compile(r"^(\d+)\.\s+(.+)$")


def _clean_title(raw: str) -> str:
    title = re.sub(r"[*_`]+", "", raw).strip()
    title = re.sub(r"\s+", " ", title).rstrip(":.- ")
    return title


def _parse_syllabus_deterministic(syllabus_text: str, course_id: UUID) -> List[TopicResponse]:
    if not syllabus_text or not syllabus_text.strip():
        return []

    parsed: List[Tuple[int, str]] = []  # (level, title)
    for raw_line in syllabus_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if m := _MD_HEADING_RE.match(line):
            parsed.append((len(m.group(1)), _clean_title(m.group(2))))
        elif m := _UNIT_LINE_RE.match(line):
            parsed.append((1, _clean_title(m.group(1))))
        elif m := _SUBNUM_RE.match(line):
            level = min(3, m.group(1).count(".") + 1)
            parsed.append((level, _clean_title(m.group(2))))
        elif m := _TOPNUM_RE.match(line):
            parsed.append((1, _clean_title(m.group(2))))

    if not parsed:
        # Fallback: treat short non-empty lines as candidate topics
        for raw_line in syllabus_text.splitlines():
            line = _clean_title(raw_line.lstrip("-*• "))
            if 3 <= len(line) <= 100:
                parsed.append((1, line))
        if not parsed:
            snippet = _clean_title(syllabus_text.strip().splitlines()[0][:80])
            if snippet:
                parsed.append((1, snippet))

    topics: List[TopicResponse] = []
    seen: set[str] = set()
    last_by_level: Dict[int, UUID] = {}

    for level, title in parsed:
        if not title or title.lower() in _SKIP_TITLES:
            continue
        key = title.lower()
        if key in seen:
            continue
        seen.add(key)

        parent_levels = [lvl for lvl in last_by_level if lvl < level]
        parent_id = last_by_level[max(parent_levels)] if parent_levels else None
        topic = TopicResponse(
            course_id=course_id,
            title=title,
            parent_id=parent_id,
            weight=1.0,
            source=TopicSource.SYLLABUS,
            order_index=len(topics),
        )
        topics.append(topic)
        last_by_level[level] = topic.id
        for deeper in [lvl for lvl in last_by_level if lvl > level]:
            del last_by_level[deeper]

    return topics


def extract_topics_from_syllabus(
    syllabus_text: str,
    course_id: UUID,
    llm_client: Any = None,
) -> List[TopicResponse]:
    """Extract ordered topics from syllabus text via LLM if configured, else deterministic parser."""
    if not syllabus_text or not syllabus_text.strip():
        return []

    if _is_llm_usable(llm_client):
        try:
            prompt = (
                "Extract an ordered list of study topics from the following course syllabus.\n"
                "Return concise topic titles, optional relative weights (default 1.0), and "
                "parent_index (0-based) if a topic is a subtopic of an earlier one.\n\n"
                f"Syllabus:\n{syllabus_text[:12000]}"
            )
            resp = _run_coro_sync(
                llm_client.generate_structured(
                    prompt=prompt,
                    response_schema=_ExtractedTopicList,
                    system_instruction="You are an academic curriculum parser.",
                )
            )
            items = getattr(getattr(resp, "parsed", None), "topics", None) or []
            if items:
                topics: List[TopicResponse] = []
                for idx, item in enumerate(items):
                    title = _clean_title(item.title)
                    if not title:
                        continue
                    parent_id = None
                    if item.parent_index is not None and 0 <= item.parent_index < len(topics):
                        parent_id = topics[item.parent_index].id
                    topics.append(
                        TopicResponse(
                            course_id=course_id,
                            title=title,
                            parent_id=parent_id,
                            weight=max(0.1, float(item.weight)),
                            source=TopicSource.SYLLABUS,
                            order_index=len(topics),
                        )
                    )
                if topics:
                    return topics
        except Exception:
            pass

    return _parse_syllabus_deterministic(syllabus_text, course_id)


def _cosine_similarity(vec_a: Any, vec_b: Any) -> float:
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    if a.ndim != 1 or b.ndim != 1 or a.shape[0] == 0 or a.shape[0] != b.shape[0]:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _lexical_similarity(topic_title: str, chunk_text: str) -> float:
    t_tokens = set(re.findall(r"[a-z0-9]+", topic_title.lower()))
    c_tokens = set(re.findall(r"[a-z0-9]+", chunk_text.lower()))
    if not t_tokens or not c_tokens:
        return 0.0
    return len(t_tokens & c_tokens) / len(t_tokens)


def map_notes_to_topics(
    topics: List[TopicResponse],
    chunks: List[Dict[str, Any]],
    topic_embeddings: Optional[Dict[Any, Any]] = None,
    threshold: float = 0.15,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Map note chunks to syllabus topics via cosine similarity and report coverage gaps."""
    mappings: List[Dict[str, Any]] = []
    mapped_topic_ids: set[UUID] = set()
    mapped_chunk_ids: set[Any] = set()

    for topic in topics:
        t_emb = None
        if topic_embeddings is not None:
            t_emb = topic_embeddings.get(topic.id)
            if t_emb is None:
                t_emb = topic_embeddings.get(str(topic.id))

        for chunk in chunks:
            c_id = chunk["id"]
            c_emb = chunk.get("embedding")
            if t_emb is not None and c_emb is not None and len(t_emb) == len(c_emb):
                score = _cosine_similarity(t_emb, c_emb)
            else:
                score = _lexical_similarity(topic.title, chunk.get("text", ""))

            if score >= threshold:
                mappings.append(
                    {
                        "topic_id": topic.id,
                        "chunk_id": c_id,
                        "score": round(float(score), 4),
                    }
                )
                mapped_topic_ids.add(topic.id)
                mapped_chunk_ids.add(c_id)

    mappings.sort(key=lambda m: m["score"], reverse=True)

    mapped_topics = [t.id for t in topics if t.id in mapped_topic_ids]
    gap_topics = [t.id for t in topics if t.id not in mapped_topic_ids]
    extra_chunk_ids = [c["id"] for c in chunks if c["id"] not in mapped_chunk_ids]
    coverage_pct = round((len(mapped_topics) / len(topics)) * 100.0, 2) if topics else 0.0

    coverage_report = {
        "mapped_topics": mapped_topics,
        "gap_topics": gap_topics,
        "extra_chunk_ids": extra_chunk_ids,
        "coverage_pct": coverage_pct,
    }
    return mappings, coverage_report
