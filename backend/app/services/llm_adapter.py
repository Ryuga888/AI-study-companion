from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from typing import Any, Optional

import httpx
import numpy as np
from pydantic import BaseModel, ValidationError

from app.config import settings

_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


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


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    fence_match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


class GeminiLLMClient(LLMClient):
    """Gemini REST API client using httpx with JSON schema validation and 1 repair retry."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key if api_key is not None else settings.GEMINI_API_KEY
        self.model = model or settings.LLM_MODEL
        self.timeout = timeout

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key.strip())

    async def _call_generate(
        self,
        client: httpx.AsyncClient,
        model_name: str,
        prompt: str,
        system_instruction: Optional[str],
    ) -> tuple[str, int, int]:
        url = f"{_GEMINI_API_BASE}/models/{model_name}:generateContent"
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.2,
            },
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        resp = await client.post(url, params={"key": self.api_key}, json=payload)
        resp.raise_for_status()
        data = resp.json()

        candidates = data.get("candidates") or []
        if not candidates:
            raise ValueError("Gemini API returned no candidates")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)

        usage = data.get("usageMetadata") or {}
        in_tok = int(usage.get("promptTokenCount", 0))
        out_tok = int(usage.get("candidatesTokenCount", 0))
        return text, in_tok, out_tok

    async def generate_structured(
        self,
        prompt: str,
        response_schema: type[BaseModel],
        model: Optional[str] = None,
        prompt_version: str = "v1",
        system_instruction: Optional[str] = None,
    ) -> LLMResponse:
        if not self.is_configured:
            raise RuntimeError("GEMINI_API_KEY is not configured")

        target_model = model or self.model
        schema_json = json.dumps(response_schema.model_json_schema(), indent=2)
        full_system = (
            (system_instruction + "\n\n" if system_instruction else "")
            + "Return ONLY valid JSON matching this JSON Schema:\n"
            + schema_json
        )

        total_in = 0
        total_out = 0

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            raw_text, in_tok, out_tok = await self._call_generate(
                client, target_model, prompt, full_system
            )
            total_in += in_tok
            total_out += out_tok

            cleaned = _strip_json_fences(raw_text)
            try:
                parsed = response_schema.model_validate_json(cleaned)
                return LLMResponse(
                    content=cleaned,
                    parsed=parsed,
                    model=target_model,
                    prompt_version=prompt_version,
                    input_tokens=total_in,
                    output_tokens=total_out,
                )
            except (ValidationError, json.JSONDecodeError, ValueError) as first_err:
                repair_prompt = (
                    f"The previous output failed JSON schema validation with error:\n{first_err}\n\n"
                    f"Original output:\n{cleaned}\n\n"
                    "Return ONLY corrected valid JSON matching the required schema."
                )
                repaired_text, r_in, r_out = await self._call_generate(
                    client, target_model, repair_prompt, full_system
                )
                total_in += r_in
                total_out += r_out
                repaired_cleaned = _strip_json_fences(repaired_text)
                parsed = response_schema.model_validate_json(repaired_cleaned)
                return LLMResponse(
                    content=repaired_cleaned,
                    parsed=parsed,
                    model=target_model,
                    prompt_version=prompt_version,
                    input_tokens=total_in,
                    output_tokens=total_out,
                )


def _local_hash_embed(text: str, dim: int = 128) -> list[float]:
    """Deterministic local feature-hashing + sublinear TF embedding using numpy."""
    vec = np.zeros(dim, dtype=np.float64)
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if not tokens:
        return vec.tolist()

    features: list[str] = list(tokens)
    for i in range(len(tokens) - 1):
        features.append(f"{tokens[i]}_{tokens[i + 1]}")

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign

    # Sublinear TF scaling + L2 normalization
    vec = np.sign(vec) * np.log1p(np.abs(vec))
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm
    return vec.tolist()


def embed_texts(
    texts: list[str],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    dim: int = 128,
) -> list[list[float]]:
    """
    Embed texts using Gemini embedding REST API if GEMINI_API_KEY is set,
    otherwise fall back to deterministic local hashing numpy vectors.
    """
    if not texts:
        return []

    key = api_key if api_key is not None else settings.GEMINI_API_KEY
    emb_model = model or settings.EMBEDDING_MODEL

    if key and key.strip():
        try:
            url = f"{_GEMINI_API_BASE}/models/{emb_model}:batchEmbedContents"
            requests_payload = [
                {
                    "model": f"models/{emb_model}",
                    "content": {"parts": [{"text": t}]},
                }
                for t in texts
            ]
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    url,
                    params={"key": key},
                    json={"requests": requests_payload},
                )
                resp.raise_for_status()
                data = resp.json()
            embeddings = [item["values"] for item in data.get("embeddings", [])]
            if len(embeddings) == len(texts):
                return embeddings
        except Exception:
            # Fall back to deterministic local embeddings if API is unreachable
            pass

    return [_local_hash_embed(t, dim=dim) for t in texts]
