from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from pydantic import BaseModel


class LLMResponse(BaseModel):
    content: str
    parsed: Optional[Any] = None
    model: str
    prompt_version: str
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


class LLMClient(ABC):
    """Provider abstraction interface for LLM calls (OpenAI, Gemini, Local, etc.)"""

    @abstractmethod
    async def generate_structured(
        self,
        prompt: str,
        response_schema: type[BaseModel],
        model: Optional[str] = None,
        prompt_version: str = "v1",
        system_instruction: Optional[str] = None,
    ) -> LLMResponse:
        """Call LLM with guaranteed schema validation and repair-retry logic."""
        pass
