from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator, Optional
from uuid import UUID, uuid4

from app.config import settings
from app.models.schemas import (
    AttemptResponse,
    CourseResponse,
    DocumentResponse,
    DocumentStatus,
    DocumentType,
    JobResponse,
    JobStatus,
    MasteryResponse,
    PlanResponse,
    PlanTaskResponse,
    QuestionResponse,
    QuestionType,
    TaskStatus,
    TaskType,
    TopicResponse,
    TopicSource,
)


def _resolve_db_path(db_path: Optional[str] = None) -> str:
    if db_path:
        return db_path
    if settings.DB_PATH:
        return settings.DB_PATH
    if settings.DATABASE_URL.startswith("sqlite:///"):
        return settings.DATABASE_URL[len("sqlite:///") :]
    return "./study_companion.db"


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    resolved = _resolve_db_path(db_path)
    if resolved != ":memory:":
        Path(resolved).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(resolved)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def _session(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS courses (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    name TEXT NOT NULL,
    exam_date TEXT NOT NULL,
    hours_per_day REAL NOT NULL DEFAULT 2.0,
    days_available TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    course_id TEXT NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    type TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'uploaded',
    file_hash TEXT NOT NULL,
    filename TEXT,
    page_count INTEGER,
    parse_quality_score REAL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    course_id TEXT NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0,
    page_start INTEGER,
    page_end INTEGER,
    section_heading TEXT,
    embedding TEXT
);

CREATE TABLE IF NOT EXISTS topics (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    course_id TEXT NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    parent_id TEXT,
    weight REAL NOT NULL DEFAULT 1.0,
    source TEXT NOT NULL DEFAULT 'syllabus',
    order_index INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS topic_chunk_map (
    topic_id TEXT NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    user_id TEXT NOT NULL,
    score REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (topic_id, chunk_id)
);

CREATE TABLE IF NOT EXISTS plans (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    course_id TEXT NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    version INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS plan_tasks (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    plan_id TEXT NOT NULL REFERENCES plans(id) ON DELETE CASCADE,
    topic_id TEXT NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
    date TEXT NOT NULL,
    type TEXT NOT NULL,
    est_minutes INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
);

CREATE TABLE IF NOT EXISTS questions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    topic_id TEXT NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
    type TEXT NOT NULL,
    stem TEXT NOT NULL,
    options TEXT,
    answer TEXT NOT NULL,
    explanation TEXT NOT NULL,
    source_chunk_ids TEXT NOT NULL,
    difficulty REAL NOT NULL DEFAULT 0.5,
    quality_flag TEXT,
    prompt_version TEXT NOT NULL DEFAULT 'v1',
    model TEXT NOT NULL DEFAULT 'gemini-2.5-flash'
);

CREATE TABLE IF NOT EXISTS attempts (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    question_id TEXT NOT NULL REFERENCES questions(id) ON DELETE CASCADE,
    response TEXT NOT NULL,
    correct INTEGER NOT NULL,
    time_ms INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS mastery (
    user_id TEXT NOT NULL,
    topic_id TEXT NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
    p_mastery REAL NOT NULL DEFAULT 0.5,
    evidence_count INTEGER NOT NULL DEFAULT 0,
    last_seen TEXT,
    next_review TEXT,
    PRIMARY KEY (user_id, topic_id)
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    attempts INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    idempotency_key TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_courses_user ON courses(user_id);
CREATE INDEX IF NOT EXISTS idx_documents_course_user ON documents(course_id, user_id);
CREATE INDEX IF NOT EXISTS idx_chunks_course_user ON chunks(course_id, user_id);
CREATE INDEX IF NOT EXISTS idx_topics_course_user ON topics(course_id, user_id);
CREATE INDEX IF NOT EXISTS idx_plans_course_user ON plans(course_id, user_id);
CREATE INDEX IF NOT EXISTS idx_questions_topic_user ON questions(topic_id, user_id);
CREATE INDEX IF NOT EXISTS idx_attempts_user ON attempts(user_id, question_id);
"""


def init_db(db_path: Optional[str] = None) -> None:
    with _session(db_path) as conn:
        conn.executescript(_SCHEMA_SQL)


# --- Row Mappers ---


def _row_to_course(row: sqlite3.Row) -> CourseResponse:
    return CourseResponse(
        id=UUID(row["id"]),
        user_id=row["user_id"],
        name=row["name"],
        exam_date=date.fromisoformat(row["exam_date"]),
        hours_per_day=row["hours_per_day"],
        days_available=json.loads(row["days_available"]),
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def _row_to_document(row: sqlite3.Row) -> DocumentResponse:
    return DocumentResponse(
        id=UUID(row["id"]),
        course_id=UUID(row["course_id"]),
        type=DocumentType(row["type"]),
        status=DocumentStatus(row["status"]),
        file_hash=row["file_hash"],
        page_count=row["page_count"],
        parse_quality_score=row["parse_quality_score"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def _row_to_chunk(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": UUID(row["id"]),
        "user_id": row["user_id"],
        "document_id": UUID(row["document_id"]),
        "course_id": UUID(row["course_id"]),
        "chunk_index": row["chunk_index"],
        "text": row["text"],
        "token_count": row["token_count"],
        "page_start": row["page_start"],
        "page_end": row["page_end"],
        "section_heading": row["section_heading"],
        "embedding": json.loads(row["embedding"]) if row["embedding"] else None,
    }


def _row_to_topic(row: sqlite3.Row) -> TopicResponse:
    return TopicResponse(
        id=UUID(row["id"]),
        course_id=UUID(row["course_id"]),
        title=row["title"],
        parent_id=UUID(row["parent_id"]) if row["parent_id"] else None,
        weight=row["weight"],
        source=TopicSource(row["source"]),
        order_index=row["order_index"],
    )


def _row_to_plan_task(row: sqlite3.Row) -> PlanTaskResponse:
    return PlanTaskResponse(
        id=UUID(row["id"]),
        plan_id=UUID(row["plan_id"]),
        topic_id=UUID(row["topic_id"]),
        date=date.fromisoformat(row["date"]),
        type=TaskType(row["type"]),
        est_minutes=row["est_minutes"],
        status=TaskStatus(row["status"]),
    )


def _row_to_question(row: sqlite3.Row) -> QuestionResponse:
    return QuestionResponse(
        id=UUID(row["id"]),
        topic_id=UUID(row["topic_id"]),
        type=QuestionType(row["type"]),
        stem=row["stem"],
        options=json.loads(row["options"]) if row["options"] is not None else None,
        answer=row["answer"],
        explanation=row["explanation"],
        source_chunk_ids=[UUID(cid) for cid in json.loads(row["source_chunk_ids"])],
        difficulty=row["difficulty"],
        quality_flag=row["quality_flag"],
        prompt_version=row["prompt_version"],
        model=row["model"],
    )


def _row_to_attempt(row: sqlite3.Row) -> AttemptResponse:
    return AttemptResponse(
        id=UUID(row["id"]),
        user_id=row["user_id"],
        question_id=UUID(row["question_id"]),
        response=row["response"],
        correct=bool(row["correct"]),
        time_ms=row["time_ms"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def _row_to_mastery(row: sqlite3.Row) -> MasteryResponse:
    return MasteryResponse(
        user_id=row["user_id"],
        topic_id=UUID(row["topic_id"]),
        p_mastery=row["p_mastery"],
        evidence_count=row["evidence_count"],
        last_seen=datetime.fromisoformat(row["last_seen"]) if row["last_seen"] else None,
        next_review=datetime.fromisoformat(row["next_review"]) if row["next_review"] else None,
    )


def _row_to_job(row: sqlite3.Row) -> JobResponse:
    return JobResponse(
        id=UUID(row["id"]),
        kind=row["kind"],
        status=JobStatus(row["status"]),
        attempts=row["attempts"],
        error=row["error"],
        idempotency_key=row["idempotency_key"],
    )


# --- Courses ---


def create_course(course: CourseResponse, db_path: Optional[str] = None) -> CourseResponse:
    with _session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO courses (id, user_id, name, exam_date, hours_per_day, days_available, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(course.id),
                course.user_id,
                course.name,
                course.exam_date.isoformat(),
                course.hours_per_day,
                json.dumps(course.days_available),
                course.created_at.isoformat(),
            ),
        )
    return course


def get_course(
    course_id: UUID | str, user_id: str, db_path: Optional[str] = None
) -> Optional[CourseResponse]:
    with _session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM courses WHERE id = ? AND user_id = ?",
            (str(course_id), user_id),
        ).fetchone()
    return _row_to_course(row) if row else None


def list_courses(user_id: str, db_path: Optional[str] = None) -> list[CourseResponse]:
    with _session(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM courses WHERE user_id = ? ORDER BY created_at DESC",
            (user_id,),
        ).fetchall()
    return [_row_to_course(r) for r in rows]


def delete_course(course_id: UUID | str, user_id: str, db_path: Optional[str] = None) -> bool:
    """Hard-delete a course and all related rows scoped by user_id."""
    cid = str(course_id)
    with _session(db_path) as conn:
        exists = conn.execute(
            "SELECT 1 FROM courses WHERE id = ? AND user_id = ?",
            (cid, user_id),
        ).fetchone()
        if not exists:
            return False

        # Explicit bottom-up delete in addition to ON DELETE CASCADE
        conn.execute(
            """
            DELETE FROM attempts
            WHERE user_id = ? AND question_id IN (
                SELECT q.id FROM questions q
                JOIN topics t ON q.topic_id = t.id
                WHERE t.course_id = ? AND t.user_id = ?
            )
            """,
            (user_id, cid, user_id),
        )
        conn.execute(
            """
            DELETE FROM mastery
            WHERE user_id = ? AND topic_id IN (
                SELECT id FROM topics WHERE course_id = ? AND user_id = ?
            )
            """,
            (user_id, cid, user_id),
        )
        conn.execute(
            """
            DELETE FROM questions
            WHERE user_id = ? AND topic_id IN (
                SELECT id FROM topics WHERE course_id = ? AND user_id = ?
            )
            """,
            (user_id, cid, user_id),
        )
        conn.execute(
            """
            DELETE FROM plan_tasks
            WHERE user_id = ? AND plan_id IN (
                SELECT id FROM plans WHERE course_id = ? AND user_id = ?
            )
            """,
            (user_id, cid, user_id),
        )
        conn.execute("DELETE FROM plans WHERE course_id = ? AND user_id = ?", (cid, user_id))
        conn.execute(
            """
            DELETE FROM topic_chunk_map
            WHERE user_id = ? AND topic_id IN (
                SELECT id FROM topics WHERE course_id = ? AND user_id = ?
            )
            """,
            (user_id, cid, user_id),
        )
        conn.execute("DELETE FROM topics WHERE course_id = ? AND user_id = ?", (cid, user_id))
        conn.execute("DELETE FROM chunks WHERE course_id = ? AND user_id = ?", (cid, user_id))
        conn.execute("DELETE FROM documents WHERE course_id = ? AND user_id = ?", (cid, user_id))
        cur = conn.execute("DELETE FROM courses WHERE id = ? AND user_id = ?", (cid, user_id))
        return cur.rowcount > 0


# --- Documents ---


def create_document(
    doc: DocumentResponse,
    user_id: str,
    filename: Optional[str] = None,
    db_path: Optional[str] = None,
) -> DocumentResponse:
    with _session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (
                id, user_id, course_id, type, status, file_hash, filename,
                page_count, parse_quality_score, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(doc.id),
                user_id,
                str(doc.course_id),
                doc.type.value,
                doc.status.value,
                doc.file_hash,
                filename,
                doc.page_count,
                doc.parse_quality_score,
                doc.created_at.isoformat(),
            ),
        )
    return doc


def get_document(
    document_id: UUID | str, user_id: str, db_path: Optional[str] = None
) -> Optional[DocumentResponse]:
    with _session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE id = ? AND user_id = ?",
            (str(document_id), user_id),
        ).fetchone()
    return _row_to_document(row) if row else None


def list_documents(
    course_id: UUID | str, user_id: str, db_path: Optional[str] = None
) -> list[DocumentResponse]:
    with _session(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM documents WHERE course_id = ? AND user_id = ? ORDER BY created_at ASC",
            (str(course_id), user_id),
        ).fetchall()
    return [_row_to_document(r) for r in rows]


def update_document_status(
    document_id: UUID | str,
    user_id: str,
    status: DocumentStatus,
    page_count: Optional[int] = None,
    parse_quality_score: Optional[float] = None,
    db_path: Optional[str] = None,
) -> Optional[DocumentResponse]:
    with _session(db_path) as conn:
        conn.execute(
            """
            UPDATE documents
            SET status = ?,
                page_count = COALESCE(?, page_count),
                parse_quality_score = COALESCE(?, parse_quality_score)
            WHERE id = ? AND user_id = ?
            """,
            (status.value, page_count, parse_quality_score, str(document_id), user_id),
        )
        row = conn.execute(
            "SELECT * FROM documents WHERE id = ? AND user_id = ?",
            (str(document_id), user_id),
        ).fetchone()
    return _row_to_document(row) if row else None


# --- Chunks ---


def save_chunks(
    course_id: UUID | str,
    document_id: UUID | str,
    user_id: str,
    chunks: list[dict[str, Any]],
    db_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    saved: list[dict[str, Any]] = []
    with _session(db_path) as conn:
        for idx, ch in enumerate(chunks):
            cid = str(ch.get("id") or uuid4())
            embedding = ch.get("embedding")
            row_dict = {
                "id": UUID(cid),
                "user_id": user_id,
                "document_id": UUID(str(document_id)),
                "course_id": UUID(str(course_id)),
                "chunk_index": int(ch.get("chunk_index", idx)),
                "text": ch["text"],
                "token_count": int(ch.get("token_count", len(ch["text"].split()))),
                "page_start": ch.get("page_start"),
                "page_end": ch.get("page_end"),
                "section_heading": ch.get("section_heading"),
                "embedding": embedding,
            }
            conn.execute(
                """
                INSERT OR REPLACE INTO chunks (
                    id, user_id, document_id, course_id, chunk_index, text,
                    token_count, page_start, page_end, section_heading, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    user_id,
                    str(document_id),
                    str(course_id),
                    row_dict["chunk_index"],
                    row_dict["text"],
                    row_dict["token_count"],
                    row_dict["page_start"],
                    row_dict["page_end"],
                    row_dict["section_heading"],
                    json.dumps(embedding) if embedding is not None else None,
                ),
            )
            saved.append(row_dict)
    return saved


def list_chunks(
    course_id: UUID | str,
    user_id: str,
    document_id: Optional[UUID | str] = None,
    db_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    with _session(db_path) as conn:
        if document_id is not None:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE course_id = ? AND document_id = ? AND user_id = ? ORDER BY chunk_index ASC",
                (str(course_id), str(document_id), user_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE course_id = ? AND user_id = ? ORDER BY chunk_index ASC",
                (str(course_id), user_id),
            ).fetchall()
    return [_row_to_chunk(r) for r in rows]


def get_chunks_by_ids(
    chunk_ids: list[UUID | str], user_id: str, db_path: Optional[str] = None
) -> list[dict[str, Any]]:
    if not chunk_ids:
        return []
    placeholders = ",".join("?" for _ in chunk_ids)
    params = [str(cid) for cid in chunk_ids] + [user_id]
    with _session(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM chunks WHERE id IN ({placeholders}) AND user_id = ?",
            params,
        ).fetchall()
    return [_row_to_chunk(r) for r in rows]


# --- Topics & Topic-Chunk Map ---


def save_topics(
    topics: list[TopicResponse], user_id: str, db_path: Optional[str] = None
) -> list[TopicResponse]:
    with _session(db_path) as conn:
        for t in topics:
            conn.execute(
                """
                INSERT OR REPLACE INTO topics (
                    id, user_id, course_id, title, parent_id, weight, source, order_index
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(t.id),
                    user_id,
                    str(t.course_id),
                    t.title,
                    str(t.parent_id) if t.parent_id else None,
                    t.weight,
                    t.source.value,
                    t.order_index,
                ),
            )
    return topics


def list_topics(
    course_id: UUID | str, user_id: str, db_path: Optional[str] = None
) -> list[TopicResponse]:
    with _session(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM topics WHERE course_id = ? AND user_id = ? ORDER BY order_index ASC",
            (str(course_id), user_id),
        ).fetchall()
    return [_row_to_topic(r) for r in rows]


def get_topic(
    topic_id: UUID | str, user_id: str, db_path: Optional[str] = None
) -> Optional[TopicResponse]:
    with _session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM topics WHERE id = ? AND user_id = ?",
            (str(topic_id), user_id),
        ).fetchone()
    return _row_to_topic(row) if row else None


def save_topic_chunk_mappings(
    mappings: list[dict[str, Any]], user_id: str, db_path: Optional[str] = None
) -> None:
    with _session(db_path) as conn:
        for m in mappings:
            conn.execute(
                """
                INSERT OR REPLACE INTO topic_chunk_map (topic_id, chunk_id, user_id, score)
                VALUES (?, ?, ?, ?)
                """,
                (str(m["topic_id"]), str(m["chunk_id"]), user_id, float(m.get("score", 0.0))),
            )


def list_chunks_for_topic(
    topic_id: UUID | str, user_id: str, db_path: Optional[str] = None
) -> list[dict[str, Any]]:
    with _session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT c.* FROM chunks c
            JOIN topic_chunk_map m ON c.id = m.chunk_id
            WHERE m.topic_id = ? AND m.user_id = ? AND c.user_id = ?
            ORDER BY m.score DESC, c.chunk_index ASC
            """,
            (str(topic_id), user_id, user_id),
        ).fetchall()
    return [_row_to_chunk(r) for r in rows]


def list_topic_chunk_mappings(
    course_id: UUID | str, user_id: str, db_path: Optional[str] = None
) -> list[dict[str, Any]]:
    with _session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT m.topic_id, m.chunk_id, m.score
            FROM topic_chunk_map m
            JOIN topics t ON m.topic_id = t.id
            WHERE t.course_id = ? AND t.user_id = ? AND m.user_id = ?
            ORDER BY m.score DESC
            """,
            (str(course_id), user_id, user_id),
        ).fetchall()
    return [
        {"topic_id": UUID(r["topic_id"]), "chunk_id": UUID(r["chunk_id"]), "score": r["score"]}
        for r in rows
    ]


# --- Plans & Plan Tasks ---


def save_plan(
    plan: PlanResponse, user_id: str, db_path: Optional[str] = None
) -> PlanResponse:
    with _session(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO plans (id, user_id, course_id, version, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(plan.id),
                user_id,
                str(plan.course_id),
                plan.version,
                plan.created_at.isoformat(),
            ),
        )
        for task in plan.tasks:
            conn.execute(
                """
                INSERT OR REPLACE INTO plan_tasks (
                    id, user_id, plan_id, topic_id, date, type, est_minutes, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(task.id),
                    user_id,
                    str(plan.id),
                    str(task.topic_id),
                    task.date.isoformat(),
                    task.type.value,
                    task.est_minutes,
                    task.status.value,
                ),
            )
    return plan


def get_latest_plan(
    course_id: UUID | str, user_id: str, db_path: Optional[str] = None
) -> Optional[PlanResponse]:
    with _session(db_path) as conn:
        plan_row = conn.execute(
            """
            SELECT * FROM plans
            WHERE course_id = ? AND user_id = ?
            ORDER BY version DESC, created_at DESC
            LIMIT 1
            """,
            (str(course_id), user_id),
        ).fetchone()
        if not plan_row:
            return None
        task_rows = conn.execute(
            "SELECT * FROM plan_tasks WHERE plan_id = ? AND user_id = ? ORDER BY date ASC",
            (plan_row["id"], user_id),
        ).fetchall()
    return PlanResponse(
        id=UUID(plan_row["id"]),
        course_id=UUID(plan_row["course_id"]),
        version=plan_row["version"],
        created_at=datetime.fromisoformat(plan_row["created_at"]),
        tasks=[_row_to_plan_task(r) for r in task_rows],
    )


def update_plan_task_status(
    task_id: UUID | str,
    user_id: str,
    status: TaskStatus,
    db_path: Optional[str] = None,
) -> Optional[PlanTaskResponse]:
    with _session(db_path) as conn:
        conn.execute(
            "UPDATE plan_tasks SET status = ? WHERE id = ? AND user_id = ?",
            (status.value, str(task_id), user_id),
        )
        row = conn.execute(
            "SELECT * FROM plan_tasks WHERE id = ? AND user_id = ?",
            (str(task_id), user_id),
        ).fetchone()
    return _row_to_plan_task(row) if row else None


# --- Questions & Attempts ---


def save_questions(
    questions: list[QuestionResponse], user_id: str, db_path: Optional[str] = None
) -> list[QuestionResponse]:
    with _session(db_path) as conn:
        for q in questions:
            conn.execute(
                """
                INSERT OR REPLACE INTO questions (
                    id, user_id, topic_id, type, stem, options, answer, explanation,
                    source_chunk_ids, difficulty, quality_flag, prompt_version, model
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(q.id),
                    user_id,
                    str(q.topic_id),
                    q.type.value,
                    q.stem,
                    json.dumps(q.options) if q.options is not None else None,
                    q.answer,
                    q.explanation,
                    json.dumps([str(cid) for cid in q.source_chunk_ids]),
                    q.difficulty,
                    q.quality_flag,
                    q.prompt_version,
                    q.model,
                ),
            )
    return questions


def list_questions(
    topic_id: UUID | str, user_id: str, db_path: Optional[str] = None
) -> list[QuestionResponse]:
    with _session(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM questions WHERE topic_id = ? AND user_id = ?",
            (str(topic_id), user_id),
        ).fetchall()
    return [_row_to_question(r) for r in rows]


def get_question(
    question_id: UUID | str, user_id: str, db_path: Optional[str] = None
) -> Optional[QuestionResponse]:
    with _session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM questions WHERE id = ? AND user_id = ?",
            (str(question_id), user_id),
        ).fetchone()
    return _row_to_question(row) if row else None


def flag_question(
    question_id: UUID | str,
    user_id: str,
    quality_flag: str,
    db_path: Optional[str] = None,
) -> Optional[QuestionResponse]:
    with _session(db_path) as conn:
        conn.execute(
            "UPDATE questions SET quality_flag = ? WHERE id = ? AND user_id = ?",
            (quality_flag, str(question_id), user_id),
        )
        row = conn.execute(
            "SELECT * FROM questions WHERE id = ? AND user_id = ?",
            (str(question_id), user_id),
        ).fetchone()
    return _row_to_question(row) if row else None


def save_attempt(
    attempt: AttemptResponse, db_path: Optional[str] = None
) -> AttemptResponse:
    with _session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO attempts (id, user_id, question_id, response, correct, time_ms, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(attempt.id),
                attempt.user_id,
                str(attempt.question_id),
                attempt.response,
                1 if attempt.correct else 0,
                attempt.time_ms,
                attempt.created_at.isoformat(),
            ),
        )
    return attempt


def list_attempts(
    user_id: str,
    question_id: Optional[UUID | str] = None,
    db_path: Optional[str] = None,
) -> list[AttemptResponse]:
    with _session(db_path) as conn:
        if question_id is not None:
            rows = conn.execute(
                "SELECT * FROM attempts WHERE user_id = ? AND question_id = ? ORDER BY created_at DESC",
                (user_id, str(question_id)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM attempts WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
    return [_row_to_attempt(r) for r in rows]


# --- Mastery ---


def upsert_mastery(
    mastery: MasteryResponse, db_path: Optional[str] = None
) -> MasteryResponse:
    with _session(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO mastery (
                user_id, topic_id, p_mastery, evidence_count, last_seen, next_review
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                mastery.user_id,
                str(mastery.topic_id),
                mastery.p_mastery,
                mastery.evidence_count,
                mastery.last_seen.isoformat() if mastery.last_seen else None,
                mastery.next_review.isoformat() if mastery.next_review else None,
            ),
        )
    return mastery


def get_mastery(
    user_id: str, topic_id: UUID | str, db_path: Optional[str] = None
) -> Optional[MasteryResponse]:
    with _session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM mastery WHERE user_id = ? AND topic_id = ?",
            (user_id, str(topic_id)),
        ).fetchone()
    return _row_to_mastery(row) if row else None


def list_mastery_for_course(
    course_id: UUID | str, user_id: str, db_path: Optional[str] = None
) -> list[MasteryResponse]:
    with _session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT m.* FROM mastery m
            JOIN topics t ON m.topic_id = t.id
            WHERE t.course_id = ? AND t.user_id = ? AND m.user_id = ?
            """,
            (str(course_id), user_id, user_id),
        ).fetchall()
    return [_row_to_mastery(r) for r in rows]


# --- Jobs ---


def create_job(
    job: JobResponse, user_id: str, db_path: Optional[str] = None
) -> JobResponse:
    now = datetime.utcnow().isoformat()
    with _session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO jobs (id, user_id, kind, status, attempts, error, idempotency_key, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(job.id),
                user_id,
                job.kind,
                job.status.value,
                job.attempts,
                job.error,
                job.idempotency_key,
                now,
                now,
            ),
        )
    return job


def get_job(
    job_id: UUID | str, user_id: str, db_path: Optional[str] = None
) -> Optional[JobResponse]:
    with _session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM jobs WHERE id = ? AND user_id = ?",
            (str(job_id), user_id),
        ).fetchone()
    return _row_to_job(row) if row else None


def update_job(
    job_id: UUID | str,
    user_id: str,
    status: JobStatus,
    attempts: Optional[int] = None,
    error: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Optional[JobResponse]:
    now = datetime.utcnow().isoformat()
    with _session(db_path) as conn:
        conn.execute(
            """
            UPDATE jobs
            SET status = ?,
                attempts = COALESCE(?, attempts),
                error = ?,
                updated_at = ?
            WHERE id = ? AND user_id = ?
            """,
            (status.value, attempts, error, now, str(job_id), user_id),
        )
        row = conn.execute(
            "SELECT * FROM jobs WHERE id = ? AND user_id = ?",
            (str(job_id), user_id),
        ).fetchone()
    return _row_to_job(row) if row else None
