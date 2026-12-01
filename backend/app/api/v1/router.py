import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from pydantic import BaseModel

from app import db
from app.ingestion.parsers import parse_document
from app.ingestion.pipeline import ingest_document
from app.ingestion.validators import ValidationError
from app.models.schemas import (
    AttemptCreate,
    AttemptResponse,
    CourseCreate,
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
    TopicCreate,
    TopicResponse,
)
from app.services.llm_adapter import GeminiLLMClient, embed_texts
from app.services.mastery import MasteryEngine
from app.services.quiz import generate_quiz_for_topic, grade_short_answer
from app.services.scheduler import SchedulerEngine
from app.services.topics import extract_topics_from_syllabus, map_notes_to_topics

api_router = APIRouter(prefix="/v1")

UPLOAD_ROOT = Path("temp/uploads")


def get_user_id(x_user_id: Optional[str] = Header(default=None, alias="X-User-Id")) -> str:
    return x_user_id or "demo-user"


class TaskStatusUpdate(BaseModel):
    status: TaskStatus


# Courses
@api_router.post("/courses", response_model=CourseResponse, status_code=status.HTTP_201_CREATED)
async def create_course(course: CourseCreate, user_id: str = Depends(get_user_id)):
    course_obj = CourseResponse(**course.model_dump(), user_id=user_id)
    return db.create_course(course_obj)


@api_router.get("/courses", response_model=List[CourseResponse])
async def list_courses(user_id: str = Depends(get_user_id)):
    return db.list_courses(user_id)


@api_router.delete("/courses/{course_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_course(course_id: UUID, user_id: str = Depends(get_user_id)):
    deleted = db.delete_course(course_id, user_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Course not found")
    course_upload_dir = UPLOAD_ROOT / str(course_id)
    if course_upload_dir.exists():
        shutil.rmtree(course_upload_dir, ignore_errors=True)
    return None


# Documents
@api_router.post("/courses/{course_id}/documents", response_model=DocumentResponse)
async def upload_document(
    course_id: UUID,
    request: Request,
    file: UploadFile = File(...),
    doc_type: Optional[DocumentType] = Form(default=None),
    user_id: str = Depends(get_user_id),
):
    course = db.get_course(course_id, user_id)
    if course is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Course not found")

    resolved_type = doc_type
    if resolved_type is None:
        qp = request.query_params.get("doc_type")
        resolved_type = DocumentType(qp) if qp else DocumentType.SYLLABUS

    doc_id = uuid4()
    safe_name = Path(file.filename or "document.txt").name
    dest_dir = UPLOAD_ROOT / str(course_id)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{doc_id}_{safe_name}"

    content = await file.read()
    dest_path.write_bytes(content)

    job = db.create_job(
        JobResponse(
            kind="ingest_document",
            status=JobStatus.RUNNING,
            attempts=1,
            idempotency_key=f"{course_id}:{doc_id}",
        ),
        user_id=user_id,
    )

    doc_created = False
    try:
        result = ingest_document(dest_path)
        doc = DocumentResponse(
            id=doc_id,
            course_id=course_id,
            type=resolved_type,
            status=DocumentStatus.EMBEDDING,
            file_hash=result.file_hash,
            page_count=len(result.parse_result.pages),
            parse_quality_score=result.quality.score,
        )
        db.create_document(doc, user_id=user_id, filename=safe_name)
        doc_created = True

        chunk_texts = [c.text for c in result.chunks]
        embeddings = embed_texts(chunk_texts) if chunk_texts else []
        chunk_dicts = [
            {
                "text": c.text,
                "token_count": c.token_count,
                "page_start": c.page_start,
                "page_end": c.page_end,
                "section_heading": c.section_heading,
                "chunk_index": c.chunk_index,
                "embedding": emb,
            }
            for c, emb in zip(result.chunks, embeddings)
        ]
        if chunk_dicts:
            db.save_chunks(course_id, doc_id, user_id, chunk_dicts)

        updated_doc = db.update_document_status(
            doc_id,
            user_id,
            DocumentStatus.READY,
            page_count=len(result.parse_result.pages),
            parse_quality_score=result.quality.score,
        )
        db.update_job(job.id, user_id, JobStatus.COMPLETED, attempts=1)
        return updated_doc or doc
    except ValidationError as exc:
        if doc_created:
            db.update_document_status(doc_id, user_id, DocumentStatus.FAILED)
        db.update_job(job.id, user_id, JobStatus.FAILED, attempts=1, error=str(exc))
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        if doc_created:
            db.update_document_status(doc_id, user_id, DocumentStatus.FAILED)
        db.update_job(job.id, user_id, JobStatus.FAILED, attempts=1, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document ingestion failed: {exc}",
        ) from exc


@api_router.get("/courses/{course_id}/documents", response_model=List[DocumentResponse])
async def list_documents(course_id: UUID, user_id: str = Depends(get_user_id)):
    if db.get_course(course_id, user_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Course not found")
    return db.list_documents(course_id, user_id)


@api_router.get("/documents/{document_id}/status", response_model=DocumentResponse)
async def get_document_status(document_id: UUID, user_id: str = Depends(get_user_id)):
    doc = db.get_document(document_id, user_id)
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return doc


# Topics
@api_router.post("/courses/{course_id}/topics/extract", response_model=List[TopicResponse])
async def extract_topics(course_id: UUID, user_id: str = Depends(get_user_id)):
    if db.get_course(course_id, user_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Course not found")

    docs = db.list_documents(course_id, user_id)
    syllabus_docs = [d for d in docs if d.type == DocumentType.SYLLABUS]
    target_docs = syllabus_docs or docs

    raw_texts: List[str] = []
    course_dir = UPLOAD_ROOT / str(course_id)
    for d in target_docs:
        matches = sorted(course_dir.glob(f"{d.id}_*")) if course_dir.exists() else []
        if matches:
            parsed = parse_document(matches[0])
            page_texts = [p.text for p in parsed.pages if p.text]
            if page_texts:
                raw_texts.append("\n".join(page_texts))
                continue
        doc_chunks = db.list_chunks(course_id, user_id, document_id=d.id)
        if doc_chunks:
            raw_texts.append("\n\n".join(c["text"] for c in doc_chunks if c.get("text")))

    if not raw_texts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No parsed syllabus or document chunks found for this course",
        )

    syllabus_text = "\n\n".join(raw_texts)
    topics = extract_topics_from_syllabus(
        syllabus_text=syllabus_text,
        course_id=course_id,
        llm_client=GeminiLLMClient(),
    )
    return db.save_topics(topics, user_id)


@api_router.get("/courses/{course_id}/topics", response_model=List[TopicResponse])
async def list_topics(course_id: UUID, user_id: str = Depends(get_user_id)):
    if db.get_course(course_id, user_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Course not found")
    return db.list_topics(course_id, user_id)


@api_router.put("/courses/{course_id}/topics", response_model=List[TopicResponse])
async def update_topics(
    course_id: UUID, topics: List[TopicCreate], user_id: str = Depends(get_user_id)
):
    if db.get_course(course_id, user_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Course not found")

    with db.get_connection() as conn:
        conn.execute(
            "DELETE FROM topics WHERE course_id = ? AND user_id = ?",
            (str(course_id), user_id),
        )
        conn.commit()

    new_topics = [
        TopicResponse(**t.model_dump(), course_id=course_id) for t in topics
    ]
    return db.save_topics(new_topics, user_id)


# Coverage & Note Mapping
@api_router.post("/courses/{course_id}/map-notes")
async def map_notes(course_id: UUID, user_id: str = Depends(get_user_id)):
    if db.get_course(course_id, user_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Course not found")

    topics = db.list_topics(course_id, user_id)
    if not topics:
        return {
            "mappings_count": 0,
            "mapped_topics": [],
            "gap_topics": [],
            "extra_chunk_ids": [],
            "coverage_pct": 0.0,
        }

    docs = db.list_documents(course_id, user_id)
    note_docs = [d for d in docs if d.type != DocumentType.SYLLABUS]
    chunks: List[Dict[str, Any]] = []
    if note_docs:
        for d in note_docs:
            chunks.extend(db.list_chunks(course_id, user_id, document_id=d.id))
    else:
        chunks = db.list_chunks(course_id, user_id)

    topic_embs = embed_texts([t.title for t in topics])
    topic_embeddings = {t.id: emb for t, emb in zip(topics, topic_embs)}

    mappings, coverage_report = map_notes_to_topics(
        topics=topics,
        chunks=chunks,
        topic_embeddings=topic_embeddings,
    )
    if mappings:
        db.save_topic_chunk_mappings(mappings, user_id)

    return {
        "mappings_count": len(mappings),
        **coverage_report,
    }


@api_router.get("/courses/{course_id}/coverage")
async def get_coverage(course_id: UUID, user_id: str = Depends(get_user_id)):
    if db.get_course(course_id, user_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Course not found")

    topics = db.list_topics(course_id, user_id)
    chunks = db.list_chunks(course_id, user_id)
    mappings = db.list_topic_chunk_mappings(course_id, user_id)

    mapped_topic_ids = {UUID(str(m["topic_id"])) for m in mappings}
    mapped_chunk_ids = {UUID(str(m["chunk_id"])) for m in mappings}

    mapped_topics = [t.id for t in topics if t.id in mapped_topic_ids]
    gap_topics = [t.id for t in topics if t.id not in mapped_topic_ids]
    extra_chunk_ids = [c["id"] for c in chunks if c["id"] not in mapped_chunk_ids]
    coverage_pct = round((len(mapped_topics) / len(topics)) * 100.0, 2) if topics else 0.0

    return {
        "mappings_count": len(mappings),
        "mapped_topics": mapped_topics,
        "gap_topics": gap_topics,
        "extra_chunk_ids": extra_chunk_ids,
        "coverage_pct": coverage_pct,
    }


# Plans
@api_router.post("/courses/{course_id}/plans", response_model=PlanResponse)
async def generate_plan(course_id: UUID, user_id: str = Depends(get_user_id)):
    course = db.get_course(course_id, user_id)
    if course is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Course not found")

    topics = db.list_topics(course_id, user_id)
    if not topics:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No topics found for course; extract or add topics first",
        )

    mappings = db.list_topic_chunk_mappings(course_id, user_id)
    topic_chunk_counts: Dict[UUID, int] = {}
    for m in mappings:
        tid = UUID(str(m["topic_id"]))
        topic_chunk_counts[tid] = topic_chunk_counts.get(tid, 0) + 1

    existing_plan = db.get_latest_plan(course_id, user_id)
    masteries = db.list_mastery_for_course(course_id, user_id)
    mastery_map = {m.topic_id: m for m in masteries}

    plan, _feasibility = SchedulerEngine.generate_plan(
        course=course,
        topics=topics,
        topic_chunk_counts=topic_chunk_counts or None,
        existing_plan=existing_plan,
        mastery_map=mastery_map or None,
    )
    return db.save_plan(plan, user_id)


@api_router.get("/courses/{course_id}/plans/current", response_model=PlanResponse)
async def get_current_plan(course_id: UUID, user_id: str = Depends(get_user_id)):
    if db.get_course(course_id, user_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Course not found")
    plan = db.get_latest_plan(course_id, user_id)
    if plan is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No plan found for course")
    return plan


@api_router.patch("/plan-tasks/{task_id}", response_model=PlanTaskResponse)
async def update_plan_task(
    task_id: UUID, body: TaskStatusUpdate, user_id: str = Depends(get_user_id)
):
    updated = db.update_plan_task_status(task_id, user_id, body.status)
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Plan task not found")
    return updated


# Quizzes & Questions
@api_router.post("/topics/{topic_id}/quizzes", response_model=List[QuestionResponse])
async def generate_quiz(
    topic_id: UUID,
    n: int = Query(default=3, ge=1, le=10),
    user_id: str = Depends(get_user_id),
):
    topic = db.get_topic(topic_id, user_id)
    if topic is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Topic not found")

    chunks = db.list_chunks_for_topic(topic_id, user_id)
    if not chunks:
        chunks = db.list_chunks(topic.course_id, user_id)
    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No study chunks available for this topic",
        )

    existing = db.list_questions(topic_id, user_id)
    questions = generate_quiz_for_topic(
        topic=topic,
        chunks=chunks,
        existing_questions=existing,
        n=n,
        llm_client=GeminiLLMClient(),
    )
    if not questions:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Could not generate valid grounded questions for this topic",
        )
    return db.save_questions(questions, user_id)


@api_router.post("/questions/{question_id}/flag", status_code=status.HTTP_200_OK)
async def flag_question(
    question_id: UUID,
    reason: str = Query(default="quality_issue"),
    user_id: str = Depends(get_user_id),
):
    flagged = db.flag_question(question_id, user_id, reason)
    if flagged is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Question not found")
    return {"status": "flagged", "question_id": str(question_id), "reason": reason}


# Attempts & Mastery
@api_router.post("/attempts", response_model=AttemptResponse)
async def submit_attempt(attempt: AttemptCreate, user_id: str = Depends(get_user_id)):
    question = db.get_question(attempt.question_id, user_id)
    if question is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Question not found")

    if question.type == QuestionType.MCQ:
        correct = attempt.response.strip().lower() == question.answer.strip().lower()
    else:
        correct, _rationale = grade_short_answer(
            question, attempt.response, llm_client=GeminiLLMClient()
        )

    attempt_obj = AttemptResponse(
        **attempt.model_dump(),
        user_id=user_id,
        correct=correct,
    )
    saved_attempt = db.save_attempt(attempt_obj)

    current_mastery = db.get_mastery(user_id, question.topic_id) or MasteryResponse(
        user_id=user_id,
        topic_id=question.topic_id,
    )
    updated_mastery = MasteryEngine.calculate_mastery(
        current_mastery=current_mastery,
        correct=correct,
        difficulty=question.difficulty,
    )
    db.upsert_mastery(updated_mastery)
    return saved_attempt


@api_router.get("/courses/{course_id}/mastery", response_model=List[MasteryResponse])
async def get_course_mastery(course_id: UUID, user_id: str = Depends(get_user_id)):
    if db.get_course(course_id, user_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Course not found")
    return db.list_mastery_for_course(course_id, user_id)
