import asyncio
from concurrent.futures import ThreadPoolExecutor
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from uuid import UUID

from pydantic import BaseModel

from app.models.schemas import QuestionResponse, QuestionType, TopicResponse

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "their",
    "this", "to", "was", "were", "which", "with", "also", "can", "into", "such",
}


class _GeneratedQuestionItem(BaseModel):
    type: QuestionType
    stem: str
    options: Optional[List[str]] = None
    answer: str
    explanation: str
    source_chunk_ids: List[str]
    difficulty: float = 0.5


class _GeneratedQuiz(BaseModel):
    questions: List[_GeneratedQuestionItem]


class _GradeResult(BaseModel):
    correct: bool
    rationale: str


def _run_coro_sync(coro: Any) -> Any:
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


def _tokenize(text: str, drop_stopwords: bool = False) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if drop_stopwords:
        filtered = [t for t in tokens if t not in _STOPWORDS]
        return filtered or tokens
    return tokens


def validate_question(
    q: QuestionResponse,
    retrieved_chunk_ids: Set[UUID],
    existing_questions: Optional[List[QuestionResponse]] = None,
) -> Tuple[bool, str]:
    """Validate grounding, completeness, MCQ invariants, and near-duplication."""
    if not q.stem.strip() or not q.answer.strip() or not q.explanation.strip():
        return False, "Question stem, answer, and explanation must be non-empty."

    if not q.source_chunk_ids:
        return False, "Question must cite at least one source_chunk_id."

    allowed_ids = {UUID(str(cid)) for cid in retrieved_chunk_ids}
    if any(UUID(str(cid)) not in allowed_ids for cid in q.source_chunk_ids):
        return False, "All source_chunk_ids must belong to retrieved_chunk_ids."

    if q.type == QuestionType.MCQ:
        if not q.options:
            return False, "MCQ must provide options."
        cleaned_opts = [opt.strip() for opt in q.options if opt and opt.strip()]
        unique_opts = {opt.lower() for opt in cleaned_opts}
        if len(unique_opts) < 2 or len(unique_opts) != len(cleaned_opts):
            return False, "MCQ must have at least 2 unique non-empty options."
        if any("all of the above" in opt.lower() for opt in cleaned_opts):
            return False, "MCQ options must not contain 'all of the above'."
        ans_norm = q.answer.strip().lower()
        matches = sum(1 for opt in cleaned_opts if opt.lower() == ans_norm)
        if matches != 1:
            return False, "MCQ answer must match exactly one option."

    if existing_questions:
        q_tokens = set(_tokenize(q.stem))
        q_norm = " ".join(_tokenize(q.stem))
        for prev in existing_questions:
            prev_norm = " ".join(_tokenize(prev.stem))
            if q_norm == prev_norm:
                return False, "Near-duplicate of an existing question."
            prev_tokens = set(_tokenize(prev.stem))
            if len(q_tokens) >= 3 and len(prev_tokens) >= 3:
                jaccard = len(q_tokens & prev_tokens) / len(q_tokens | prev_tokens)
                if jaccard >= 0.80:
                    return False, "Near-duplicate of an existing question."

    return True, "valid"


def _extract_sentences(chunks: List[Dict[str, Any]]) -> List[Tuple[UUID, str]]:
    sentences: List[Tuple[UUID, str]] = []
    for chunk in chunks:
        cid = UUID(str(chunk["id"]))
        text = (chunk.get("text") or "").strip()
        if not text:
            continue
        parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        long_parts = [p for p in parts if len(p) >= 25 and len(p.split()) >= 5]
        for s in long_parts or [text]:
            sentences.append((cid, s))
    return sentences


def _extract_key_terms(text: str) -> List[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-]{3,}", text)
    seen: set[str] = set()
    terms: List[str] = []
    for w in words:
        low = w.lower()
        if low in _STOPWORDS or low in seen:
            continue
        seen.add(low)
        terms.append(w)
    return terms


def _build_deterministic_quiz(
    topic: TopicResponse,
    chunks: List[Dict[str, Any]],
    retrieved_chunk_ids: Set[UUID],
    existing: List[QuestionResponse],
    needed: int,
) -> List[QuestionResponse]:
    sentences = _extract_sentences(chunks)
    if not sentences:
        return []

    term_pool = _extract_key_terms(" ".join(s for _, s in sentences))
    fallback_distractors = ["Unrelated factor", "Secondary process", "Alternative mechanism"]

    generated: List[QuestionResponse] = []
    pool_existing = list(existing)
    idx = 0
    max_attempts = max(needed * 4, len(sentences) * 2)

    while len(generated) < needed and idx < max_attempts:
        cid, sentence = sentences[idx % len(sentences)]
        q_type = QuestionType.MCQ if idx % 2 == 0 else QuestionType.SHORT_ANSWER
        sent_terms = _extract_key_terms(sentence)
        variant = idx // len(sentences)

        candidate: Optional[QuestionResponse] = None
        if q_type == QuestionType.MCQ and sent_terms:
            target = sent_terms[(idx + variant) % len(sent_terms)]
            blanked = re.sub(
                rf"\b{re.escape(target)}\b", "_____", sentence, count=1, flags=re.IGNORECASE
            )
            if blanked == sentence:
                blanked = f"{sentence} (____)"

            distractors = [
                t for t in term_pool if t.lower() != target.lower()
            ][:3]
            for fb in fallback_distractors:
                if len(distractors) >= 3:
                    break
                if fb.lower() != target.lower() and all(fb.lower() != d.lower() for d in distractors):
                    distractors.append(fb)

            options = [target] + distractors[:3]
            shift = idx % len(options)
            options = options[shift:] + options[:shift]

            candidate = QuestionResponse(
                topic_id=topic.id,
                type=QuestionType.MCQ,
                stem=f"Regarding {topic.title}, which term completes: \"{blanked}\"?",
                options=options,
                answer=target,
                explanation=f"From source notes: \"{sentence}\"",
                source_chunk_ids=[cid],
                difficulty=0.5,
                model="deterministic-offline",
            )
        else:
            focus = sent_terms[variant % len(sent_terms)] if sent_terms else topic.title
            candidate = QuestionResponse(
                topic_id=topic.id,
                type=QuestionType.SHORT_ANSWER,
                stem=f"In {topic.title}, what do the notes state about {focus} (item {idx + 1})?",
                options=None,
                answer=sentence,
                explanation=f"Grounded in source notes: \"{sentence}\"",
                source_chunk_ids=[cid],
                difficulty=0.5,
                model="deterministic-offline",
            )

        ok, _ = validate_question(candidate, retrieved_chunk_ids, pool_existing)
        if ok:
            generated.append(candidate)
            pool_existing.append(candidate)
        idx += 1

    return generated


def generate_quiz_for_topic(
    topic: TopicResponse,
    chunks: List[Dict[str, Any]],
    existing_questions: Optional[List[QuestionResponse]] = None,
    n: int = 3,
    llm_client: Any = None,
) -> List[QuestionResponse]:
    """Generate n grounded MCQ & short-answer questions for a topic."""
    if not chunks or n <= 0:
        return []

    retrieved_chunk_ids = {UUID(str(c["id"])) for c in chunks}
    pool_existing = list(existing_questions or [])
    accepted: List[QuestionResponse] = []

    if _is_llm_usable(llm_client):
        try:
            chunk_block = "\n\n".join(
                f"[chunk_id={c['id']}]\n{(c.get('text') or '')[:1500]}"
                for c in chunks[:8]
            )
            avoid = "\n".join(f"- {q.stem}" for q in pool_existing[:10])
            prompt = (
                f"Generate {n} study questions (mix of 'mcq' and 'short_answer') for topic "
                f"'{topic.title}'.\nEvery question MUST be grounded in the chunks below and "
                "include valid source_chunk_ids from those chunks. MCQs must have 4 unique options "
                "with exactly 1 matching answer and never 'all of the above'.\n"
                + (f"Avoid duplicating:\n{avoid}\n" if avoid else "")
                + f"\nChunks:\n{chunk_block}"
            )
            resp = _run_coro_sync(
                llm_client.generate_structured(
                    prompt=prompt,
                    response_schema=_GeneratedQuiz,
                    system_instruction="You are a rigorous academic quiz author.",
                )
            )
            items = getattr(getattr(resp, "parsed", None), "questions", None) or []
            for item in items:
                if len(accepted) >= n:
                    break
                try:
                    cids = [UUID(str(cid)) for cid in item.source_chunk_ids]
                except ValueError:
                    continue
                q = QuestionResponse(
                    topic_id=topic.id,
                    type=item.type,
                    stem=item.stem,
                    options=item.options,
                    answer=item.answer,
                    explanation=item.explanation,
                    source_chunk_ids=cids,
                    difficulty=max(0.0, min(1.0, float(item.difficulty))),
                    model=getattr(resp, "model", "gemini-2.5-flash"),
                    prompt_version=getattr(resp, "prompt_version", "v1"),
                )
                ok, _ = validate_question(q, retrieved_chunk_ids, pool_existing)
                if ok:
                    accepted.append(q)
                    pool_existing.append(q)
        except Exception:
            pass

    if len(accepted) < n:
        accepted.extend(
            _build_deterministic_quiz(
                topic=topic,
                chunks=chunks,
                retrieved_chunk_ids=retrieved_chunk_ids,
                existing=pool_existing,
                needed=n - len(accepted),
            )
        )

    return accepted[:n]


def grade_short_answer(
    question: QuestionResponse,
    user_response: str,
    llm_client: Any = None,
) -> Tuple[bool, str]:
    """Grade a short-answer response via LLM if configured, else token-overlap rubric."""
    if not user_response or not user_response.strip():
        return False, "No answer provided."

    if _is_llm_usable(llm_client):
        try:
            prompt = (
                f"Question: {question.stem}\n"
                f"Expected Answer: {question.answer}\n"
                f"Student Response: {user_response}\n"
                "Determine if the student response is correct and give a brief 1-sentence rationale."
            )
            resp = _run_coro_sync(
                llm_client.generate_structured(
                    prompt=prompt,
                    response_schema=_GradeResult,
                    system_instruction="You are a fair, concise academic grader.",
                )
            )
            parsed = getattr(resp, "parsed", None)
            if parsed is not None:
                return bool(parsed.correct), str(parsed.rationale)
        except Exception:
            pass

    ans_tokens = set(_tokenize(question.answer, drop_stopwords=True))
    resp_tokens = set(_tokenize(user_response, drop_stopwords=True))
    if not ans_tokens:
        return False, "Unable to grade against empty reference answer."

    ans_norm = " ".join(_tokenize(question.answer))
    resp_norm = " ".join(_tokenize(user_response))
    if len(ans_tokens) <= 2 and ans_norm and ans_norm in resp_norm:
        return True, "Exact key-term match with expected answer."

    matched = len(ans_tokens & resp_tokens)
    recall = matched / len(ans_tokens)
    correct = recall >= 0.5
    rationale = f"Matched {matched}/{len(ans_tokens)} key concepts ({recall:.0%} overlap)."
    return correct, rationale
