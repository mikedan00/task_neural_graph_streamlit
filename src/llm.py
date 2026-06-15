from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "google/gemma-4-26B-A4B-it:deepinfra"
DEFAULT_CANDIDATES = (
    "google/gemma-4-26B-A4B-it:deepinfra,"
    "google/gemma-4-26B-A4B-it:novita,"
    "google/gemma-4-31B-it:deepinfra,"
    "google/gemma-4-31B-it:together,"
    "Qwen/Qwen3.5-9B:together,"
    "Qwen/Qwen2.5-7B-Instruct:together"
)


@dataclass
class LLMSettings:
    engine: str = "hf_api"
    hf_token: str = ""
    router_model: str = DEFAULT_MODEL
    model_candidates: str = DEFAULT_CANDIDATES
    temperature: float = 0.2
    max_tokens: int = 1200


def get_env_settings() -> LLMSettings:
    return LLMSettings(
        engine=os.getenv("LLM_ENGINE", "hf_api"),
        hf_token=os.getenv("HF_TOKEN", ""),
        router_model=os.getenv("HF_ROUTER_MODEL", DEFAULT_MODEL),
        model_candidates=os.getenv("HF_MODEL_CANDIDATES", DEFAULT_CANDIDATES),
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
        max_tokens=int(os.getenv("LLM_MAX_TOKENS", "1200")),
    )


def iter_candidate_models(settings: LLMSettings) -> Iterable[str]:
    seen: set[str] = set()
    for model in [settings.router_model, *settings.model_candidates.split(",")]:
        model = model.strip()
        if model and model not in seen:
            seen.add(model)
            yield model


def call_hf_router(
    messages: list[dict],
    settings: LLMSettings | None = None,
    timeout: int = 120,
) -> dict:
    """Call Hugging Face Router through its OpenAI-compatible endpoint.

    The model string can include a provider suffix, e.g. `model-id:deepinfra`.
    Candidate models are tried in order until one succeeds.
    """
    settings = settings or get_env_settings()
    if settings.engine != "hf_api":
        raise ValueError(f"Unsupported LLM_ENGINE: {settings.engine}")
    if not settings.hf_token:
        raise ValueError("HF_TOKEN is missing. Set it in .env or Streamlit secrets.")

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai package is required. Run: pip install openai") from exc

    client = OpenAI(base_url="https://router.huggingface.co/v1", api_key=settings.hf_token, timeout=timeout)
    errors: list[str] = []
    for model in iter_candidate_models(settings):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
            )
            return {
                "ok": True,
                "model": model,
                "content": response.choices[0].message.content or "",
                "raw": response.model_dump() if hasattr(response, "model_dump") else str(response),
            }
        except Exception as exc:  # keep trying fallback models
            errors.append(f"{model}: {type(exc).__name__}: {exc}")
    return {"ok": False, "model": "", "content": "", "errors": errors}


def summarize_plan_with_llm(goal: str, plan: dict, settings: LLMSettings | None = None) -> dict:
    messages = [
        {
            "role": "system",
            "content": "당신은 AI 에이전트 실행 플랜 감사관입니다. 경험 기반 플랜의 타당성, 누락 위험, 개선 포인트를 한국어로 간결하게 분석하세요.",
        },
        {
            "role": "user",
            "content": f"목표:\n{goal}\n\n경험 기반 플랜 JSON:\n{plan}",
        },
    ]
    return call_hf_router(messages, settings=settings)
