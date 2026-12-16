"""Pydantic models: what the LLM must return, and what we write to disk."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


# ---------- LLM-facing (enforced via forced tool-calling + validation) ----------
class LLMLeader(BaseModel):
    name: str = Field(description="Full name of the person, as written on the site")
    title: Optional[str] = Field(None, description="Role/title exactly as stated; null if not stated")
    linkedin_url: Optional[str] = Field(
        None,
        description="LinkedIn profile URL. ONLY use a URL from the provided 'LinkedIn links' list "
        "that clearly belongs to this person; otherwise null. Never guess or construct one.",
    )


class CompanyIntelLLM(BaseModel):
    company_overview: str = Field(
        description="Exactly two sentences: what the company does, and for whom / how it is differentiated."
    )
    target_audience: str = Field(
        description="Ideal customer profile, e.g. 'Developers building backend applications'. Be specific."
    )
    contact_emails: list[str] = Field(
        default_factory=list,
        description="Public/generic emails (contact@, sales@, support@...) that literally appear in the "
        "'Emails found' list. Empty list if none.",
    )
    leadership: list[LLMLeader] = Field(
        default_factory=list,
        description="Founders, executives and named team leads explicitly presented on the site. "
        "Exclude customer testimonials, blog authors and anonymous roles.",
    )
    confidence_score: float = Field(
        ge=0.0, le=1.0,
        description="0.0-1.0 estimate of how complete and well-supported your extraction is given the "
        "content provided (0.9+ = every field clearly supported; <0.5 = mostly guesses/missing).",
    )
    confidence_rationale: str = Field(description="One sentence justifying the score.")


class LeadershipOnlyLLM(BaseModel):
    leadership: list[LLMLeader] = Field(default_factory=list)


class PageChoiceLLM(BaseModel):
    urls: list[str] = Field(
        default_factory=list, max_length=2,
        description="Up to 2 URLs copied verbatim from the candidate list, most likely to name team "
        "members and link their LinkedIn profiles. Empty if none look promising.",
    )


# ---------- Output ----------
class Leader(BaseModel):
    name: str
    title: Optional[str] = None
    linkedin_url: Optional[str] = None
    source: Literal["website", "search"] = "website"


class PageInfo(BaseModel):
    url: str
    status: Optional[int] = None
    method: str = "playwright"
    ok: bool = False
    error: Optional[str] = None
    raw_chars: int = 0
    clean_chars: int = 0


class UsageStats(BaseModel):
    llm_calls: int = 0
    search_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: Optional[float] = None


class DomainResult(BaseModel):
    domain: str
    status: Literal["success", "partial", "failed"] = "failed"
    company_overview: Optional[str] = None
    target_audience: Optional[str] = None
    contact_emails: list[str] = Field(default_factory=list)
    leadership: list[Leader] = Field(default_factory=list)
    data_confidence_score: float = 0.0
    confidence_details: dict[str, Any] = Field(default_factory=dict)
    pages: list[PageInfo] = Field(default_factory=list)
    usage: UsageStats = Field(default_factory=UsageStats)
    errors: list[str] = Field(default_factory=list)
    scraped_at: str = ""
    duration_seconds: float = 0.0
