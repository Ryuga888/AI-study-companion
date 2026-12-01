from datetime import datetime, timedelta
from typing import List, Optional
from app.models.schemas import MasteryResponse


class MasteryEngine:
    """
    Deterministic Mastery Tracking Engine.
    Implements Beta(alpha, beta) posterior updating with recency decay.
    """

    PRIOR_ALPHA: float = 2.0
    PRIOR_BETA: float = 2.0
    MIN_EVIDENCE_THRESHOLD: int = 5  # Below this, mastery is "unknown"
    HALF_LIFE_DAYS: float = 14.0

    @staticmethod
    def _naive_utc(dt: datetime) -> datetime:
        return dt.replace(tzinfo=None) if dt.tzinfo is not None else dt

    @classmethod
    def calculate_mastery(
        cls,
        current_mastery: MasteryResponse,
        correct: bool,
        difficulty: float = 0.5,
        now: Optional[datetime] = None,
    ) -> MasteryResponse:
        now_dt = cls._naive_utc(now or datetime.utcnow())
        weight = max(0.25, 1.0 + (difficulty - 0.5))

        # Reconstruct accumulated alpha/beta from current_mastery
        total_strength = cls.PRIOR_ALPHA + cls.PRIOR_BETA + current_mastery.evidence_count
        prev_alpha = current_mastery.p_mastery * total_strength
        prev_beta = (1.0 - current_mastery.p_mastery) * total_strength

        # Apply recency decay toward prior based on time elapsed since last_seen
        if current_mastery.last_seen is not None and current_mastery.evidence_count > 0:
            last_dt = cls._naive_utc(current_mastery.last_seen)
            days_elapsed = max(0.0, (now_dt - last_dt).total_seconds() / 86400.0)
            if days_elapsed > 0.0:
                decay = 0.5 ** (days_elapsed / cls.HALF_LIFE_DAYS)
                prev_alpha = cls.PRIOR_ALPHA + (prev_alpha - cls.PRIOR_ALPHA) * decay
                prev_beta = cls.PRIOR_BETA + (prev_beta - cls.PRIOR_BETA) * decay

        alpha = max(0.1, prev_alpha) + (weight if correct else 0.0)
        beta_param = max(0.1, prev_beta) + (weight if not correct else 0.0)

        p_mastery = round(alpha / (alpha + beta_param), 4)
        evidence = current_mastery.evidence_count + 1
        next_review = cls.compute_next_review(p_mastery, now_dt)

        return MasteryResponse(
            user_id=current_mastery.user_id,
            topic_id=current_mastery.topic_id,
            p_mastery=p_mastery,
            evidence_count=evidence,
            last_seen=now_dt,
            next_review=next_review,
        )

    @classmethod
    def is_weak_topic(cls, mastery: MasteryResponse, threshold: float = 0.6) -> bool:
        if mastery.evidence_count < cls.MIN_EVIDENCE_THRESHOLD:
            return False  # Status is "unknown", not weak
        return mastery.p_mastery < threshold

    @classmethod
    def get_topic_status(cls, mastery: MasteryResponse) -> str:
        if mastery.evidence_count < cls.MIN_EVIDENCE_THRESHOLD:
            return "unknown"
        if mastery.p_mastery < 0.6:
            return "weak"
        if mastery.p_mastery < 0.8:
            return "developing"
        return "mastered"

    @classmethod
    def compute_next_review(
        cls, p_mastery: float, last_seen: Optional[datetime] = None
    ) -> datetime:
        base = cls._naive_utc(last_seen or datetime.utcnow())
        if p_mastery < 0.4:
            days = 1
        elif p_mastery < 0.6:
            days = 2
        elif p_mastery < 0.8:
            days = 4
        else:
            days = 7
        return base + timedelta(days=days)

    @classmethod
    def should_replan(
        cls, masteries: List[MasteryResponse], now: Optional[datetime] = None
    ) -> bool:
        now_dt = cls._naive_utc(now or datetime.utcnow())
        for m in masteries:
            if cls.is_weak_topic(m):
                return True
            if m.next_review is not None and cls._naive_utc(m.next_review) <= now_dt:
                return True
        return False
