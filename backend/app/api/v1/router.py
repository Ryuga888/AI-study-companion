from typing import List
from uuid import UUID
from fastapi import APIRouter, HTTPException, status
from app.models.schemas import (
    CourseCreate,
    CourseResponse,
    DocumentResponse,
    DocumentType,
    DocumentStatus,
    TopicCreate,
    TopicResponse,
    PlanResponse,
    QuestionResponse,
    AttemptCreate,
    AttemptResponse,
    MasteryResponse,
)

api_router = APIRouter(prefix="/v1")


# Courses
@api_router.post("/courses", response_model=CourseResponse, status_code=status.HTTP_201_CREATED)
async def create_course(course: CourseCreate):
    return CourseResponse(**course.model_dump(), user_id="demo-user")


@api_router.delete("/courses/{course_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_course(course_id: UUID):
    # Hard delete course including vectors and files
    return None


# Documents
@api_router.post("/courses/{course_id}/documents", response_model=DocumentResponse)
async def upload_document(course_id: UUID, doc_type: DocumentType = DocumentType.SYLLABUS):
    return DocumentResponse(
        course_id=course_id,
        type=doc_type,
        status=DocumentStatus.UPLOADED,
        file_hash="placeholder_hash",
    )


@api_router.get("/documents/{document_id}/status", response_model=DocumentResponse)
async def get_document_status(document_id: UUID):
    return DocumentResponse(
        id=document_id,
        course_id=UUID("00000000-0000-0000-0000-000000000000"),
        type=DocumentType.SYLLABUS,
        status=DocumentStatus.READY,
        file_hash="placeholder_hash",
        parse_quality_score=0.95,
    )


# Topics
@api_router.get("/courses/{course_id}/topics", response_model=List[TopicResponse])
async def list_topics(course_id: UUID):
    return []


@api_router.put("/courses/{course_id}/topics", response_model=List[TopicResponse])
async def update_topics(course_id: UUID, topics: List[TopicCreate]):
    return [TopicResponse(**t.model_dump(), course_id=course_id) for t in topics]


# Plans
@api_router.post("/courses/{course_id}/plans", response_model=PlanResponse)
async def generate_plan(course_id: UUID):
    return PlanResponse(course_id=course_id)


@api_router.get("/courses/{course_id}/plans/current", response_model=PlanResponse)
async def get_current_plan(course_id: UUID):
    return PlanResponse(course_id=course_id)


# Quizzes & Questions
@api_router.post("/topics/{topic_id}/quizzes", response_model=List[QuestionResponse])
async def generate_quiz(topic_id: UUID):
    return []


@api_router.post("/questions/{question_id}/flag", status_code=status.HTTP_200_OK)
async def flag_question(question_id: UUID, reason: str = "quality_issue"):
    return {"status": "flagged", "question_id": str(question_id), "reason": reason}


# Attempts & Mastery
@api_router.post("/attempts", response_model=AttemptResponse)
async def submit_attempt(attempt: AttemptCreate):
    return AttemptResponse(
        **attempt.model_dump(),
        user_id="demo-user",
        correct=True,
    )


@api_router.get("/courses/{course_id}/mastery", response_model=List[MasteryResponse])
async def get_course_mastery(course_id: UUID):
    return []
