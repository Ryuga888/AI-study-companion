import sys
from pathlib import Path
from datetime import date, timedelta
from uuid import uuid4

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from app.models.schemas import CourseResponse, TopicResponse, MasteryResponse
from app.services.scheduler import SchedulerEngine
from app.services.mastery import MasteryEngine


def test_scheduler_feasibility():
    """Verify deterministic feasibility calculation."""
    course = CourseResponse(
        id=uuid4(),
        user_id="test-user",
        name="Biology 101",
        exam_date=date.today() + timedelta(days=10),
        hours_per_day=2.0,
        days_available=[0, 1, 2, 3, 4, 5, 6],
    )
    topics = [
        TopicResponse(id=uuid4(), course_id=course.id, title="Topic A"),
        TopicResponse(id=uuid4(), course_id=course.id, title="Topic B"),
    ]
    report = SchedulerEngine.check_feasibility(course, topics, est_minutes_per_topic=120)
    assert report.is_feasible is True
    assert report.available_minutes == 1200
    assert report.required_minutes == 240


def test_mastery_beta_update():
    """Verify Beta posterior update rule."""
    topic_id = uuid4()
    initial = MasteryResponse(
        user_id="test-user",
        topic_id=topic_id,
        p_mastery=0.5,
        evidence_count=0,
    )
    updated = MasteryEngine.calculate_mastery(initial, correct=True, difficulty=0.5)
    assert updated.evidence_count == 1
    assert updated.p_mastery > 0.5  # Increased on correct attempt
    assert not MasteryEngine.is_weak_topic(updated)  # Not enough evidence yet


if __name__ == "__main__":
    print("Running baseline self-checks...")
    test_scheduler_feasibility()
    test_mastery_beta_update()
    print("All baseline checks passed successfully!")
