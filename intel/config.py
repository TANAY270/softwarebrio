"""Runtime settings, loaded from environment variables (.env supported)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

# pyrefly: ignore[missing-import]
from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODELS = {
    "anthropic": "claude-haiku-4-5",
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
    "groq": "openai/gpt-oss-120b",
    "together": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    "ollama": "llama3.1",
}
KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "together": "TOGETHER_API_KEY",
    "ollama": "OLLAMA_API_KEY",
}
BASE_URLS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "groq": "https://api.groq.com/openai/v1",
    "together": "https://api.together.xyz/v1",
    "ollama": "http://127.0.0.1:11434/v1",
}

# USD per 1M tokens (input, output). Matched by model-name prefix. Verify against your
# provider's pricing page, or override with LLM_PRICE_IN_PER_MTOK / LLM_PRICE_OUT_PER_MTOK.
PRICING_PER_MTOK = {
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "llama-3.3-70b-versatile": (0.59, 0.79),
}


def _float(name: str) -> Optional[float]:
    v = os.getenv(name)
    return float(v) if v else None


@dataclass
class Settings:
    provider: str
    model: str
    api_key: Optional[str]
    base_url: Optional[str]
    tavily_api_key: Optional[str]
    price_in: Optional[float]
    price_out: Optional[float]
    max_pages: int = 6               # homepage + up to N-1 subpages per domain
    max_chars_per_page: int = 9000   # cleaned markdown cap per page (~2.2k tokens)
    max_total_chars: int = 30000     # total LLM context cap per domain (~7.5k tokens)
    page_timeout_ms: int = 30000
    retries: int = 1                 # extra browser attempts on timeouts / 5xx
    concurrency: int = 2             # domains processed in parallel
    domain_timeout_s: int = 480      # hard cap per domain
    politeness_delay_s: float = 0.7
    headless: bool = True
    fetch_sitemap: bool = True


def load_settings(**overrides) -> Settings:
    provider = (overrides.pop("provider", None) or os.getenv("LLM_PROVIDER", "anthropic")).lower()
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"Unsupported LLM_PROVIDER '{provider}'. Use: {', '.join(DEFAULT_MODELS)}")
    api_key = os.getenv(KEY_ENV[provider])
    if provider == "gemini" and not api_key:
        api_key = os.getenv("GOOGLE_API_KEY")
    if provider == "ollama" and not api_key:
        api_key = "ollama"  # local server does not check the key; the OpenAI client requires one
    base_url = os.getenv("OLLAMA_BASE_URL") if provider == "ollama" else None
    base_url = base_url or BASE_URLS.get(provider)
    s = Settings(
        provider=provider,
        model=overrides.pop("model", None) or os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider],
        api_key=api_key,
        base_url=base_url,
        tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
        price_in=_float("LLM_PRICE_IN_PER_MTOK"),
        price_out=_float("LLM_PRICE_OUT_PER_MTOK"),
    )
    for k, v in overrides.items():
        if v is not None:
            setattr(s, k, v)
    return s
