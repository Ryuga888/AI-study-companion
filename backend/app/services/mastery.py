from typing import Tuple
from app.models.schemas import MasteryResponse


class MasteryEngine:
    """
    Deterministic Mastery Tracking Engine.
    Implements Beta(alpha, beta) posterior updating based on quiz attempt evidence.
    """

    # Prior parameters
    PRIOR_ALPHA: float = 2.0
    PRIOR_BETA: float = 2.0
    MIN_EVIDENCE_THRESHOLD: int = 5  # Below this, mastery is "unknown"

    @classmethod
    def calculate_mastery(
        cls,
        current_mastery: MasteryResponse,
        correct: bool,
        difficulty: float = 0.5,
    ) -> MasteryResponse:
        # ponytail: naive uniform weight per question; upgrade to IRT/BKT and recency decay later
        weight = 1.0 + (difficulty - 0.5)

        # Estimate effective successes and failures from prior + evidence
        evidence = current_mastery.evidence_count + 1
        alpha = cls.PRIOR_ALPHA + (weight if correct else 0.0)
        beta_param = cls.PRIOR_BETA + (weight if not correct else 0.0)

        p_mastery = alpha / (alpha + beta_param)

        return MasteryResponse(
            user_id=current_mastery.user_id,
            topic_id=current_mastery.topic_id,
            p_mastery=round(p_mastery, 4),
            evidence_count=evidence,
        )

    @classmethod
    def is_weak_topic(cls, mastery: MasteryResponse, threshold: float = 0.6) -> bool:
        if mastery.evidence_count < cls.MIN_EVIDENCE_THRESHOLD:
            return False  # Status is "unknown", not weak
        return mastery.p_mastery < threshold
