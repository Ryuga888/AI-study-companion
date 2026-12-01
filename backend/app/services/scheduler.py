import math
from collections import defaultdict
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple
from uuid import UUID, uuid4

from app.models.schemas import (
    CourseResponse,
    MasteryResponse,
    PlanResponse,
    PlanTaskResponse,
    TaskStatus,
    TaskType,
    TopicResponse,
)


class FeasibilityReport:
    def __init__(
        self,
        is_feasible: bool,
        required_minutes: int,
        available_minutes: int,
        message: str,
        tradeoffs: Optional[List[str]] = None,
    ):
        self.is_feasible = is_feasible
        self.required_minutes = required_minutes
        self.available_minutes = available_minutes
        self.message = message
        self.tradeoffs = tradeoffs or []


class SchedulerEngine:
    """
    Deterministic Study Plan Generator.
    Rule: Dates, hours, intervals, and task ordering are strictly code-driven, never LLM hallucinated.
    """

    DEFAULT_MINUTES_PER_TOPIC = 120
    MINUTES_PER_CHUNK = 20
    MIN_TOPIC_MINUTES = 30
    MAX_BLOCK_MINUTES = 60
    REVIEW_TASK_MINUTES = 25
    QUIZ_TASK_MINUTES = 20

    @classmethod
    def _study_dates(cls, course: CourseResponse, start_date: Optional[date] = None) -> List[date]:
        today = start_date or date.today()
        days_until_exam = (course.exam_date - today).days
        if days_until_exam <= 0:
            return []
        allowed = set(course.days_available)
        return [
            today + timedelta(days=i)
            for i in range(days_until_exam)
            if (today + timedelta(days=i)).weekday() in allowed
        ]

    @classmethod
    def _topic_effort_minutes(
        cls,
        topic: TopicResponse,
        est_minutes_per_topic: int = DEFAULT_MINUTES_PER_TOPIC,
        topic_chunk_counts: Optional[Dict[UUID, int]] = None,
        mastery: Optional[MasteryResponse] = None,
    ) -> int:
        if topic_chunk_counts is not None and topic.id in topic_chunk_counts:
            base = max(cls.MIN_TOPIC_MINUTES, topic_chunk_counts[topic.id] * cls.MINUTES_PER_CHUNK)
        else:
            base = est_minutes_per_topic

        effort = int(round(base * max(0.0, topic.weight)))
        if mastery is not None and mastery.evidence_count >= 5 and mastery.p_mastery < 0.6:
            effort = int(round(effort * 1.25))
        return max(0, effort)

    @classmethod
    def check_feasibility(
        cls,
        course: CourseResponse,
        topics: List[TopicResponse],
        est_minutes_per_topic: int = DEFAULT_MINUTES_PER_TOPIC,
        topic_chunk_counts: Optional[Dict[UUID, int]] = None,
    ) -> FeasibilityReport:
        study_dates = cls._study_dates(course)
        required_minutes = sum(
            cls._topic_effort_minutes(t, est_minutes_per_topic, topic_chunk_counts)
            for t in topics
        )

        if not study_dates:
            msg = "Exam date must be in the future with at least one available study day."
            return FeasibilityReport(
                is_feasible=False,
                required_minutes=required_minutes,
                available_minutes=0,
                message=msg,
                tradeoffs=["Move exam date to the future or enable study days."],
            )

        available_minutes = int(len(study_dates) * course.hours_per_day * 60)
        is_feasible = available_minutes >= required_minutes

        if is_feasible:
            return FeasibilityReport(
                is_feasible=True,
                required_minutes=required_minutes,
                available_minutes=available_minutes,
                message="Plan is feasible.",
                tradeoffs=[],
            )

        deficit = required_minutes - available_minutes
        needed_hours = round(required_minutes / (len(study_dates) * 60), 1)
        extra_days = math.ceil(deficit / max(1, int(course.hours_per_day * 60)))
        tradeoffs = [
            f"Increase daily study time from {course.hours_per_day}h to {needed_hours}h/day.",
            f"Add {extra_days} more study day(s) (extend exam date or enable more weekdays).",
            f"Reduce scope by ~{deficit} minutes (defer lowest-weight topics).",
        ]
        msg = (
            f"Insufficient time: {required_minutes}m needed vs {available_minutes}m available. "
            + " ".join(tradeoffs)
        )
        return FeasibilityReport(
            is_feasible=False,
            required_minutes=required_minutes,
            available_minutes=available_minutes,
            message=msg,
            tradeoffs=tradeoffs,
        )

    @classmethod
    def generate_plan(
        cls,
        course: CourseResponse,
        topics: List[TopicResponse],
        topic_chunk_counts: Optional[Dict[UUID, int]] = None,
        existing_plan: Optional[PlanResponse] = None,
        mastery_map: Optional[Dict[UUID, MasteryResponse]] = None,
    ) -> Tuple[PlanResponse, FeasibilityReport]:
        report = cls.check_feasibility(
            course, topics, topic_chunk_counts=topic_chunk_counts
        )
        plan_id = uuid4()
        version = (existing_plan.version + 1) if existing_plan is not None else 1
        tasks: List[PlanTaskResponse] = []
        daily_used: Dict[date, int] = defaultdict(int)
        completed_learn_topics = set()

        if existing_plan is not None:
            for t in existing_plan.tasks:
                if t.status == TaskStatus.COMPLETED:
                    tasks.append(
                        PlanTaskResponse(
                            id=uuid4(),
                            plan_id=plan_id,
                            topic_id=t.topic_id,
                            date=t.date,
                            type=t.type,
                            est_minutes=t.est_minutes,
                            status=TaskStatus.COMPLETED,
                        )
                    )
                    daily_used[t.date] += t.est_minutes
                    if t.type == TaskType.LEARN:
                        completed_learn_topics.add(t.topic_id)

        study_dates = cls._study_dates(course)
        if not study_dates or not topics:
            return (
                PlanResponse(id=plan_id, course_id=course.id, version=version, tasks=tasks),
                report,
            )

        max_daily = int(course.hours_per_day * 60)

        # Reserve final 10-15% of study days as revision/mock buffer
        if len(study_dates) >= 4:
            buffer_count = max(1, min(len(study_dates) - 1, round(len(study_dates) * 0.12)))
            learn_dates = study_dates[:-buffer_count]
            buffer_dates = study_dates[-buffer_count:]
        else:
            learn_dates = study_dates
            buffer_dates = []

        def add_task(d: date, topic_id: UUID, task_type: TaskType, minutes: int) -> bool:
            if d >= course.exam_date or minutes <= 0:
                return False
            remaining = max_daily - daily_used[d]
            if remaining < minutes:
                return False
            tasks.append(
                PlanTaskResponse(
                    id=uuid4(),
                    plan_id=plan_id,
                    topic_id=topic_id,
                    date=d,
                    type=task_type,
                    est_minutes=minutes,
                    status=TaskStatus.PENDING,
                )
            )
            daily_used[d] += minutes
            return True

        # 1. Schedule LEARN tasks in prerequisite order (order_index)
        ordered_topics = sorted(topics, key=lambda t: (t.order_index, str(t.id)))
        learn_end_dates: Dict[UUID, date] = {}
        day_idx = 0

        for topic in ordered_topics:
            if topic.id in completed_learn_topics:
                learn_end_dates[topic.id] = learn_dates[0]
                continue

            mastery = mastery_map.get(topic.id) if mastery_map else None
            remaining_effort = cls._topic_effort_minutes(
                topic, topic_chunk_counts=topic_chunk_counts, mastery=mastery
            )
            while remaining_effort > 0 and day_idx < len(learn_dates):
                d = learn_dates[day_idx]
                avail = max_daily - daily_used[d]
                if avail <= 0:
                    day_idx += 1
                    continue
                chunk = min(cls.MAX_BLOCK_MINUTES, remaining_effort, avail)
                add_task(d, topic.id, TaskType.LEARN, chunk)
                learn_end_dates[topic.id] = d
                remaining_effort -= chunk
                if daily_used[d] >= max_daily:
                    day_idx += 1

        # 2. Prioritize weak topics for spaced REVIEW & QUIZ tasks
        def review_priority(t: TopicResponse) -> Tuple[int, float, float, int]:
            m = mastery_map.get(t.id) if mastery_map else None
            is_weak = 0 if (m is not None and m.evidence_count >= 5 and m.p_mastery < 0.6) else 1
            p_m = m.p_mastery if m is not None else 0.5
            return (is_weak, p_m, -t.weight, t.order_index)

        prioritized_topics = sorted(topics, key=review_priority)

        for topic in prioritized_topics:
            anchor = learn_end_dates.get(topic.id, learn_dates[0])
            # Quiz task on next available study date after learn anchor
            quiz_target = anchor + timedelta(days=1)
            for d in study_dates:
                if d >= quiz_target and add_task(d, topic.id, TaskType.QUIZ, cls.QUIZ_TASK_MINUTES):
                    break
            # Spaced review task ~3 days after learn anchor
            review_target = anchor + timedelta(days=3)
            for d in study_dates:
                if d >= review_target and add_task(d, topic.id, TaskType.REVIEW, cls.REVIEW_TASK_MINUTES):
                    break

        # 3. Fill revision/mock buffer days
        if buffer_dates:
            topic_idx = 0
            for d in buffer_dates:
                while max_daily - daily_used[d] >= cls.QUIZ_TASK_MINUTES and prioritized_topics:
                    t = prioritized_topics[topic_idx % len(prioritized_topics)]
                    t_type = TaskType.REVIEW if topic_idx % 2 == 0 else TaskType.QUIZ
                    mins = cls.REVIEW_TASK_MINUTES if t_type == TaskType.REVIEW else cls.QUIZ_TASK_MINUTES
                    if max_daily - daily_used[d] < mins:
                        mins = max_daily - daily_used[d]
                    if not add_task(d, t.id, t_type, mins):
                        break
                    topic_idx += 1

        type_rank = {TaskType.LEARN: 0, TaskType.REVIEW: 1, TaskType.QUIZ: 2}
        tasks.sort(key=lambda t: (t.date, type_rank.get(t.type, 3)))

        return (
            PlanResponse(id=plan_id, course_id=course.id, version=version, tasks=tasks),
            report,
        )
