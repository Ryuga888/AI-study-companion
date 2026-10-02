from datetime import date, timedelta
from typing import List, Tuple
from app.models.schemas import CourseResponse, PlanTaskResponse, TaskType, TopicResponse


class FeasibilityReport:
    def __init__(self, is_feasible: bool, required_minutes: int, available_minutes: int, message: str):
        self.is_feasible = is_feasible
        self.required_minutes = required_minutes
        self.available_minutes = available_minutes
        self.message = message


class SchedulerEngine:
    """
    Deterministic Study Plan Generator.
    Rule: Dates, hours, intervals, and task ordering are strictly code-driven, never LLM hallucinated.
    """

    @staticmethod
    def check_feasibility(
        course: CourseResponse,
        topics: List[TopicResponse],
        est_minutes_per_topic: int = 120,
    ) -> FeasibilityReport:
        today = date.today()
        days_until_exam = (course.exam_date - today).days
        if days_until_exam <= 0:
            return FeasibilityReport(
                is_feasible=False,
                required_minutes=len(topics) * est_minutes_per_topic,
                available_minutes=0,
                message="Exam date must be in the future.",
            )

        # Count available days
        study_days = 0
        for i in range(days_until_exam):
            d = today + timedelta(days=i)
            if d.weekday() in course.days_available:
                study_days += 1

        available_minutes = int(study_days * course.hours_per_day * 60)
        required_minutes = len(topics) * est_minutes_per_topic

        # ponytail: naive equal effort heuristic; upgrade with chunk token counts + topic weight later
        is_feasible = available_minutes >= required_minutes
        msg = "Plan is feasible." if is_feasible else (
            f"Insufficient time: {required_minutes}m needed vs {available_minutes}m available. "
            "Consider raising daily study hours or reducing scope."
        )

        return FeasibilityReport(
            is_feasible=is_feasible,
            required_minutes=required_minutes,
            available_minutes=available_minutes,
            message=msg,
        )
