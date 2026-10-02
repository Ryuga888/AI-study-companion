from datetime import date, datetime
from enum import Enum
from typing import Any, List, Optional
from uuid import UUID, uuid4
from pydantic import BaseModel, Field


# Enums
class DocumentType(str, Enum):
    SYLLABUS = "syllabus"
    NOTES = "notes"
    PAST_PAPER = "past_paper"


class DocumentStatus(str, Enum):
    UPLOADED = "uploaded"
    PARSING = "parsing"
    PARSED = "parsed"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    READY = "ready"
    FAILED = "failed"


class TopicSource(str, Enum):
    SYLLABUS = "syllabus"
    INFERRED = "inferred"
    USER = "user"


class TaskType(str, Enum):
    LEARN = "learn"
    REVIEW = "review"
    QUIZ = "quiz"


class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    MISSED = "missed"


class QuestionType(str, Enum):
    MCQ = "mcq"
    SHORT_ANSWER = "short_answer"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


# Course Schemas
class CourseCreate(BaseModel):
    name: str
    exam_date: date
    hours_per_day: float = Field(default=2.0, ge=0.5, le=16.0)
    days_available: List[int] = Field(default=[0, 1, 2, 3, 4, 5, 6], description="0=Mon, 6=Sun")


class CourseResponse(CourseCreate):
    id: UUID = Field(default_factory=uuid4)
    user_id: str
    created_at: datetime = Field(default_factory=datetime.utcnow)


# Document Schemas
class DocumentResponse(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    course_id: UUID
    type: DocumentType
    status: DocumentStatus = DocumentStatus.UPLOADED
    file_hash: str
    page_count: Optional[int] = None
    parse_quality_score: Optional[float] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


# Topic Schemas
class TopicCreate(BaseModel):
    title: str
    parent_id: Optional[UUID] = None
    weight: float = Field(default=1.0, ge=0.0)
    source: TopicSource = TopicSource.SYLLABUS
    order_index: int = 0


class TopicResponse(TopicCreate):
    id: UUID = Field(default_factory=uuid4)
    course_id: UUID


# Plan & Task Schemas
class PlanTaskResponse(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    plan_id: UUID
    topic_id: UUID
    date: date
    type: TaskType
    est_minutes: int
    status: TaskStatus = TaskStatus.PENDING


class PlanResponse(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    course_id: UUID
    version: int = 1
    created_at: datetime = Field(default_factory=datetime.utcnow)
    tasks: List[PlanTaskResponse] = []


# Question & Quiz Schemas
class QuestionResponse(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    topic_id: UUID
    type: QuestionType
    stem: str
    options: Optional[List[str]] = None
    answer: str
    explanation: str
    source_chunk_ids: List[UUID]
    difficulty: float = Field(default=0.5, ge=0.0, le=1.0)
    quality_flag: Optional[str] = None
    prompt_version: str = "v1"
    model: str = "gemini-2.5-flash"


class AttemptCreate(BaseModel):
    question_id: UUID
    response: str
    time_ms: int


class AttemptResponse(AttemptCreate):
    id: UUID = Field(default_factory=uuid4)
    user_id: str
    correct: bool
    created_at: datetime = Field(default_factory=datetime.utcnow)


# Mastery Schemas
class MasteryResponse(BaseModel):
    user_id: str
    topic_id: UUID
    p_mastery: float = 0.5
    evidence_count: int = 0
    last_seen: Optional[datetime] = None
    next_review: Optional[datetime] = None


# Job Schemas
class JobResponse(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    kind: str
    status: JobStatus = JobStatus.QUEUED
    attempts: int = 0
    error: Optional[str] = None
    idempotency_key: Optional[str] = None
