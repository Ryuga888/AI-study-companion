# AI Study Companion

An intelligent study companion that turns your syllabus and notes into a deterministic study plan, generates grounded quizzes, tracks mastery per topic, and re-plans as you improve.

> **Core Insight**: The value is the closed loop: **syllabus → topic graph → plan → quizzes → mastery estimates → re-plan**.
> LLM handles language extraction and generation; scheduling and mastery tracking are deterministic code.

---

## Baseline Project Structure

```text
AI study companion/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── v1/
│   │   │       └── router.py      # Core endpoints (courses, docs, topics, plans, quizzes, mastery)
│   │   ├── models/
│   │   │   └── schemas.py        # Pydantic schemas mirroring PRD §4 data model
│   │   ├── services/
│   │   │   ├── llm_adapter.py    # Provider abstraction (LLMClient)
│   │   │   ├── scheduler.py      # Deterministic study planner engine
│   │   │   └── mastery.py        # Deterministic Beta posterior mastery engine
│   │   ├── config.py             # App & environment configuration
│   │   └── main.py               # FastAPI application entry point
│   ├── .env.example
│   └── requirements.txt
├── evals/
│   └── README.md                 # Evaluation harness & golden sets specification
├── frontend/
│   └── README.md                 # Frontend view architecture (Next.js)
├── tests/
│   └── test_baseline.py          # Runnable self-checks for deterministic engines
└── .gitignore
```

---

## Quickstart

### 1. Backend Setup
```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Or on Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Run Self-Checks
```bash
python tests/test_baseline.py
```

### 3. Run API Server
```bash
cd backend
uvicorn app.main:app --reload --port 8000
```
Visit `http://localhost:8000/docs` for the interactive Swagger documentation.

---

## Phased Roadmap (Slow & Steady)

- [x] **Phase 0 (Baseline Skeleton)**: Core directory structure, Pydantic contracts (§4), API surface (§7), deterministic scheduler & mastery stubs, provider-agnostic LLM interface, runnable tests.
- [ ] **Phase 1 (Ingestion & Chunking)**: Document parsers (PDF, DOCX, TXT), parse quality scoring, chunking with metadata, embedding pipeline.
- [ ] **Phase 2 (Topic Graph Extraction)**: Syllabus topic extraction, topic tree review endpoints, notes-to-topic mapping with coverage gaps.
- [ ] **Phase 3 (Deterministic Planner)**: Weighted allocation algorithm, prerequisite ordering, buffer policy, and feasibility checks.
- [ ] **Phase 4 (Quiz Generation & Validation)**: Grounded question generator with strict JSON schema, chunk citations, and anti-hallucination validation passes.
- [ ] **Phase 5 (Mastery Engine & Adaptive Re-plan)**: Beta posterior updates, weak-topic identification, and re-planning triggers.
