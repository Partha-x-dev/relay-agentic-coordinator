from __future__ import annotations

import os
import re
from typing import TypeVar
from uuid import uuid4

import requests
from pydantic import BaseModel, ValidationError

from schemas import ReviewQueueItem

T = TypeVar("T", bound=BaseModel)

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
MIN_CONFIDENCE = 0.60


def _strip_markdown_fences(raw: str) -> str:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def call_local_llm(
    system_prompt: str,
    user_prompt: str,
    schema_cls: type[T],
    source_agent: str,
    source_file: str = "",
    day_label: str = "",
    model: str = OLLAMA_MODEL,
    ollama_url: str = OLLAMA_URL,
    timeout_sec: int = 45,
) -> tuple[T | None, ReviewQueueItem | None]:
    """
    Calls local Ollama with JSON mode, validates against Pydantic schema,
    retries once on invalid JSON/schema, and routes failures to a human review queue.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    last_error = ""
    last_raw = ""

    for attempt in range(2):
        try:
            resp = requests.post(
                ollama_url,
                json={
                    "model": model,
                    "messages": messages,
                    "format": "json",
                    "stream": False,
                    "options": {"temperature": 0.1},
                },
                timeout=timeout_sec,
            )
            resp.raise_for_status()
            last_raw = resp.json().get("message", {}).get("content", "")
            cleaned = _strip_markdown_fences(last_raw)
            parsed = schema_cls.model_validate_json(cleaned)

            confidence = getattr(parsed, "confidence", 1.0)
            if isinstance(confidence, (int, float)) and confidence < MIN_CONFIDENCE:
                return None, ReviewQueueItem(
                    item_id=f"rev_{uuid4().hex[:8]}",
                    source_agent=source_agent,
                    reason=f"Low model confidence ({confidence:.2f} < {MIN_CONFIDENCE})",
                    raw_payload=parsed.model_dump(),
                    source_file=source_file,
                    day_label=day_label,
                )

            return parsed, None

        except (requests.RequestException, ValidationError, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt == 0:
                messages.append({"role": "assistant", "content": last_raw or "{}"})
                messages.append({
                    "role": "user",
                    "content": (
                        f"Your previous JSON failed validation with error:\n{last_error}\n"
                        f"Return ONLY valid JSON matching the schema."
                    ),
                })

    return None, ReviewQueueItem(
        item_id=f"rev_{uuid4().hex[:8]}",
        source_agent=source_agent,
        reason=f"Local model failed or returned invalid schema after 1 retry: {last_error}",
        raw_payload={"raw_response": last_raw, "prompt_excerpt": user_prompt[:300]},
        source_file=source_file,
        day_label=day_label,
    )