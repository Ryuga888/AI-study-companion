"""End-to-end closed-loop API tests using FastAPI TestClient and a temporary SQLite DB."""
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path
from uuid import UUID

from fastapi.testclient import TestClient

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from app import db
from app.api.v1 import router as v1_router
from app.config import settings
from app.main import create_app


SYLLABUS_MD = """# Introduction to Computer Science

## 1. Algorithms and Complexity
Asymptotic notation, Big-O analysis, recursion, and divide-and-conquer sorting algorithms.

## 2. Data Structures
Arrays, linked lists, stacks, queues, hash tables, binary search trees, and heaps.

## 3. Graph Theory
Breadth-first search, depth-first search, shortest paths with Dijkstra, and minimum spanning trees.
"""

NOTES_MD = """# Algorithms and Complexity
Asymptotic notation measures how algorithm runtime grows with input size n.
Big-O gives an upper bound on worst-case time complexity.
Merge sort uses divide-and-conquer to achieve O(n log n) time complexity.
Recursion solves a problem by breaking it into smaller subproblems with a base case.

# Data Structures
A hash table maps keys to values using a hash function for average O(1) lookup.
A binary search tree maintains left children smaller than the parent and right children larger.
Stacks follow last-in first-out (LIFO) ordering, whereas queues follow first-in first-out (FIFO) ordering.

# Graph Theory
Breadth-first search explores neighbors level by level using a queue and finds shortest paths in unweighted graphs.
Depth-first search explores as far as possible along each branch before backtracking.
Dijkstra algorithm computes shortest paths from a source vertex in a weighted graph with non-negative edges.
"""


def test_full_closed_loop_e2e():
    """Verify the entire study companion closed loop via FastAPI TestClient."""
    orig_db_path = settings.DB_PATH
    orig_db_url = settings.DATABASE_URL
    orig_api_key = settings.GEMINI_API_KEY
    orig_upload_root = v1_router.UPLOAD_ROOT

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db_file = tmp_path / "test_e2e.db"
        upload_dir = tmp_path / "uploads"

        settings.DB_PATH = str(db_file)
        settings.DATABASE_URL = f"sqlite:///{db_file}"
        settings.GEMINI_API_KEY = ""
        v1_router.UPLOAD_ROOT = upload_dir

        try:
            app = create_app()
            headers = {"X-User-Id": "e2e-user"}

            with TestClient(app) as client:
                # 0. Health and frontend smoke check
                health = client.get("/health")
                assert health.status_code == 200
                assert health.json()["status"] == "healthy"

                home = client.get("/")
                assert home.status_code == 200

                # 1. Create course
                exam_date = date.today() + timedelta(days=14)
                course_payload = {
                    "name": "CS 101",
                    "exam_date": exam_date.isoformat(),
                    "hours_per_day": 2.0,
                    "days_available": [0, 1, 2, 3, 4, 5, 6],
                }
                res = client.post("/v1/courses", json=course_payload, headers=headers)
                assert res.status_code == 201, res.text
                course = res.json()
                course_id = course["id"]

                courses_list = client.get("/v1/courses", headers=headers)
                assert courses_list.status_code == 200
                assert any(c["id"] == course_id for c in courses_list.json())

                # 2. Upload syllabus (.md)
                res = client.post(
                    f"/v1/courses/{course_id}/documents",
                    files={"file": ("syllabus.md", SYLLABUS_MD.encode("utf-8"), "text/markdown")},
                    data={"doc_type": "syllabus"},
                    headers=headers,
                )
                assert res.status_code == 200, res.text
                syllabus_doc = res.json()
                assert syllabus_doc["status"] == "ready"
                assert syllabus_doc["type"] == "syllabus"

                doc_status = client.get(
                    f"/v1/documents/{syllabus_doc['id']}/status", headers=headers
                )
                assert doc_status.status_code == 200
                assert doc_status.json()["status"] == "ready"

                # 3. Extract topics
                res = client.post(f"/v1/courses/{course_id}/topics/extract", headers=headers)
                assert res.status_code == 200, res.text
                topics = res.json()
                assert len(topics) >= 3
                topic_titles = [t["title"] for t in topics]
                assert any("Algorithms" in title for title in topic_titles)

                # 4. Upload notes (.txt / .md)
                res = client.post(
                    f"/v1/courses/{course_id}/documents",
                    files={"file": ("notes.txt", NOTES_MD.encode("utf-8"), "text/plain")},
                    data={"doc_type": "notes"},
                    headers=headers,
                )
                assert res.status_code == 200, res.text
                notes_doc = res.json()
                assert notes_doc["status"] == "ready"

                docs_list = client.get(f"/v1/courses/{course_id}/documents", headers=headers)
                assert docs_list.status_code == 200
                assert len(docs_list.json()) == 2

                # 5. Map notes & check coverage
                res = client.post(f"/v1/courses/{course_id}/map-notes", headers=headers)
                assert res.status_code == 200, res.text
                map_result = res.json()
                assert map_result["mappings_count"] > 0
                assert map_result["coverage_pct"] > 0.0

                cov = client.get(f"/v1/courses/{course_id}/coverage", headers=headers)
                assert cov.status_code == 200, cov.text
                assert cov.json()["mappings_count"] == map_result["mappings_count"]

                # 6. Generate deterministic plan & verify property invariants
                res1 = client.post(f"/v1/courses/{course_id}/plans", headers=headers)
                assert res1.status_code == 200, res1.text
                plan1 = res1.json()
                assert plan1["version"] == 1
                assert len(plan1["tasks"]) > 0

                # Invariant A: no task scheduled on or after exam_date
                for task in plan1["tasks"]:
                    assert task["date"] < exam_date.isoformat(), f"Task {task} on/after exam_date"

                # Invariant B: total minutes per day <= hours_per_day * 60, and total <= available
                daily_minutes = {}
                for task in plan1["tasks"]:
                    daily_minutes[task["date"]] = daily_minutes.get(task["date"], 0) + task["est_minutes"]
                max_daily = int(course_payload["hours_per_day"] * 60)
                for day_str, mins in daily_minutes.items():
                    assert mins <= max_daily, f"Day {day_str} exceeded {max_daily} mins: {mins}"

                study_days = sum(
                    1
                    for offset in range((exam_date - date.today()).days)
                    if (date.today() + timedelta(days=offset)).weekday()
                    in course_payload["days_available"]
                )
                total_available_minutes = study_days * max_daily
                total_planned_minutes = sum(t["est_minutes"] for t in plan1["tasks"])
                assert total_planned_minutes <= total_available_minutes

                # Invariant C: determinism across identical state regenerations
                res2 = client.post(f"/v1/courses/{course_id}/plans", headers=headers)
                assert res2.status_code == 200, res2.text
                plan2 = res2.json()
                assert plan2["version"] == 2
                sig1 = [(t["topic_id"], t["date"], t["type"], t["est_minutes"]) for t in plan1["tasks"]]
                sig2 = [(t["topic_id"], t["date"], t["type"], t["est_minutes"]) for t in plan2["tasks"]]
                assert sig1 == sig2, "Plan generation should be deterministic"

                # Verify current plan & task status update
                curr_plan = client.get(f"/v1/courses/{course_id}/plans/current", headers=headers)
                assert curr_plan.status_code == 200
                assert curr_plan.json()["version"] == 2

                first_task_id = plan2["tasks"][0]["id"]
                patch_res = client.patch(
                    f"/v1/plan-tasks/{first_task_id}",
                    json={"status": "completed"},
                    headers=headers,
                )
                assert patch_res.status_code == 200
                assert patch_res.json()["status"] == "completed"

                # 7. Generate grounded quiz & verify citations exist in chunks
                target_topic_id = topics[0]["id"]
                quiz_res = client.post(
                    f"/v1/topics/{target_topic_id}/quizzes?n=3", headers=headers
                )
                assert quiz_res.status_code == 200, quiz_res.text
                questions = quiz_res.json()
                assert len(questions) >= 1

                course_chunks = db.list_chunks(UUID(course_id), "e2e-user")
                valid_chunk_ids = {str(c["id"]) for c in course_chunks}
                for q in questions:
                    assert len(q["source_chunk_ids"]) >= 1
                    for cid in q["source_chunk_ids"]:
                        assert cid in valid_chunk_ids, f"Citation {cid} not in course chunks"

                # 8. Submit attempts & verify mastery updates
                q0 = questions[0]
                attempt_res = client.post(
                    "/v1/attempts",
                    json={
                        "question_id": q0["id"],
                        "response": q0["answer"],
                        "time_ms": 2500,
                    },
                    headers=headers,
                )
                assert attempt_res.status_code == 200, attempt_res.text
                attempt = attempt_res.json()
                assert attempt["correct"] is True

                mastery_res = client.get(f"/v1/courses/{course_id}/mastery", headers=headers)
                assert mastery_res.status_code == 200, mastery_res.text
                masteries = mastery_res.json()
                assert len(masteries) == 1
                assert masteries[0]["topic_id"] == target_topic_id
                assert masteries[0]["evidence_count"] == 1
                assert masteries[0]["p_mastery"] > 0.5

                # 9. Flag question
                flag_res = client.post(
                    f"/v1/questions/{q0['id']}/flag?reason=ambiguous", headers=headers
                )
                assert flag_res.status_code == 200, flag_res.text
                assert flag_res.json()["status"] == "flagged"
                flagged_q = db.get_question(UUID(q0["id"]), "e2e-user")
                assert flagged_q is not None
                assert flagged_q.quality_flag == "ambiguous"

                # 10. Hard delete course & verify cascade
                del_res = client.delete(f"/v1/courses/{course_id}", headers=headers)
                assert del_res.status_code == 204, del_res.text

                after_courses = client.get("/v1/courses", headers=headers).json()
                assert all(c["id"] != course_id for c in after_courses)
                assert client.get(f"/v1/courses/{course_id}/topics", headers=headers).status_code == 404
                assert db.list_documents(UUID(course_id), "e2e-user") == []
                assert db.list_chunks(UUID(course_id), "e2e-user") == []
                assert db.list_topics(UUID(course_id), "e2e-user") == []
                assert db.list_questions(UUID(target_topic_id), "e2e-user") == []
                assert db.list_mastery_for_course(UUID(course_id), "e2e-user") == []
        finally:
            settings.DB_PATH = orig_db_path
            settings.DATABASE_URL = orig_db_url
            settings.GEMINI_API_KEY = orig_api_key
            v1_router.UPLOAD_ROOT = orig_upload_root


if __name__ == "__main__":
    print("Running E2E closed-loop tests...")
    test_full_closed_loop_e2e()
    print("All E2E tests passed successfully!")
