"""Step 3b: build a compact LLM context, extract structured intel, then verify it against the page facts."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from .cleaner import CleanedPage
from .config import Settings
from .cost import CostTracker
from .llm import LLMClient, structured_call
from .schemas import CompanyIntelLLM, Leader, LeadershipOnlyLLM, LLMLeader, NextPagesLLM
from .utils import canonical, normalize_linkedin

GENERIC_PREFIXES = {
    "info", "contact", "hello", "hi", "sales", "support", "help", "team", "press", "media", "partners",
    "security", "careers", "jobs", "legal", "privacy", "billing", "enterprise", "business", "office", "inquiries",
}

SYSTEM_PROMPT = """You are a precise B2B research analyst. You receive cleaned text scraped from a company's \
public website and must fill in a structured record by calling the provided tool.

Rules:
- Use ONLY the supplied content. Do not use outside knowledge for emails, people or LinkedIn URLs.
- company_overview: exactly two sentences, factual, no marketing fluff.
- target_audience: the specific customer/user segment the product is built for.
- contact_emails: only addresses present in the 'Emails found' list; prefer generic/public inboxes.
- leadership: only people explicitly presented as founders, executives or team leads. Never include customer \
testimonials, blog/post authors, or people named only as examples.
- linkedin_url: copy a URL from the 'LinkedIn profile links' list ONLY when the link's text/context clearly \
identifies that person. Otherwise null. Never invent URLs.
- If something is not in the content, leave it empty/null rather than guessing.
- confidence_score: be conservative. Missing team page, no emails, or thin content should lower it."""

LEADERS_SYSTEM_PROMPT = """You extract company leadership from web search snippets. Call the tool with people \
who are explicitly described as founders/executives of the given company. Use only the snippets. \
Only set linkedin_url if a linkedin.com/in/ URL for that person appears in the snippets. Otherwise null."""

NEXT_PAGE_SYSTEM = """You are choosing which pages on a company's own website to open next. \
Call the tool with at most 2 URLs copied exactly from the candidate list. \
Prefer pages that are likely to name founders or leadership, describe the company, or list a public contact email. \
If none of the candidates look useful, return an empty list. Never invent a URL."""


@dataclass
class Facts:
    emails: list[str] = field(default_factory=list)
    people: list[dict] = field(default_factory=list)
    company_linkedin: list[str] = field(default_factory=list)


def collect_facts(pages: list[CleanedPage]) -> Facts:
    f = Facts()
    for p in pages:
        f.emails += [e for e in p.emails if e not in f.emails]
        f.people += [x for x in p.linkedin_people if x["url"] not in {y["url"] for y in f.people}]
        f.company_linkedin += [u for u in p.linkedin_company if u not in f.company_linkedin]
    return f


def build_context(
    domain: str, pages: list[CleanedPage], facts: Facts, settings: Settings, max_total_chars: Optional[int] = None
) -> str:
    parts = [f"Company domain: {domain}\n"]
    budget = settings.max_total_chars if max_total_chars is None else max_total_chars
    for p in pages:  # homepage is first; later pages get whatever budget remains
        if budget <= 500:
            break
        body = [f"=== PAGE: {p.url} | title: {p.title} ==="]
        if p.meta_description:
            body.append(f"Meta description: {p.meta_description}")
        if p.jsonld:
            body.append(f"Structured data: {p.jsonld}")
        body.append(p.markdown[: min(settings.max_chars_per_page, budget)])
        block = "\n".join(body)
        parts.append(block)
        budget -= len(block)
    parts.append("\n=== DETERMINISTICALLY EXTRACTED FACTS ===")
    parts.append("Emails found: " + (", ".join(facts.emails[:15]) or "(none)"))
    if facts.company_linkedin:
        parts.append("Company LinkedIn: " + ", ".join(facts.company_linkedin[:2]))
    parts.append("LinkedIn profile links (url | link text | nearby text):")
    parts += [f"- {x['url']} | {x['text']} | {x['context']}" for x in facts.people[:25]] or ["(none)"]
    return "\n".join(parts)


def match_linkedin_by_name(name: str, people: list[dict]) -> Optional[str]:
    toks = [t for t in re.findall(r"[a-z]+", name.lower()) if len(t) > 1]
    if len(toks) < 2:
        return None
    for x in people:
        hay = f"{x['url']} {x['text']} {x['context']}".lower()
        if toks[0] in hay and toks[-1] in hay:
            return x["url"]
    return None


def verify_leaders(raw: list[LLMLeader], allowed_li: set[str], people: list[dict], source: str) -> list[Leader]:
    """Drop hallucinated LinkedIn URLs, backfill from page links by name match, dedupe."""
    out: list[Leader] = []
    seen: set[str] = set()
    for l in raw:
        key = re.sub(r"\s+", " ", l.name.strip().lower())
        if not key or key in seen:
            continue
        seen.add(key)
        url = normalize_linkedin(l.linkedin_url)
        if url not in allowed_li:
            url = None
        url = url or match_linkedin_by_name(l.name, people)
        out.append(Leader(name=l.name.strip(), title=(l.title or None), linkedin_url=url, source=source))
    return out


def verify_emails(raw: list[str], found: list[str]) -> list[str]:
    fs = set(found)
    chosen = []
    for e in raw:
        e = e.strip().lower()
        if e in fs and e not in chosen:
            chosen.append(e)
    if not chosen:  # LLM returned nothing usable: fall back to generic inboxes we actually saw
        chosen = [e for e in found if e.split("@")[0] in GENERIC_PREFIXES][:5]
    return chosen


async def extract_company(
    llm: LLMClient, tracker: CostTracker, domain: str, pages: list[CleanedPage], settings: Settings,
    source: str = "website",
) -> tuple[CompanyIntelLLM, list[str], list[Leader], Facts]:
    facts = collect_facts(pages)
    try:
        raw = await structured_call(
            llm, CompanyIntelLLM,
            system=SYSTEM_PROMPT,
            user=build_context(domain, pages, facts, settings),
            tool_name="record_company_intel",
            tool_description="Record the structured intelligence extracted about the company.",
            tracker=tracker,
        )
    except Exception as exc:
        msg = str(exc).lower()
        if any(tok in msg for tok in ("413", "too large", "rate_limit_exceeded", "context_length", "tokens per minute")):
            reduced = max(6000, settings.max_total_chars // 2)
            raw = await structured_call(
                llm, CompanyIntelLLM,
                system=SYSTEM_PROMPT,
                user=build_context(domain, pages, facts, settings, max_total_chars=reduced),
                tool_name="record_company_intel",
                tool_description="Record the structured intelligence extracted about the company.",
                tracker=tracker,
            )
        else:
            raise
    emails = verify_emails(raw.contact_emails, facts.emails)
    leaders = verify_leaders(raw.leadership, {x["url"] for x in facts.people}, facts.people, source)
    return raw, emails, leaders, facts


async def extract_leaders_from_snippets(
    llm: LLMClient, tracker: CostTracker, domain: str, context: str, allowed_li: set[str]
) -> list[Leader]:
    res = await structured_call(
        llm, LeadershipOnlyLLM,
        system=LEADERS_SYSTEM_PROMPT,
        user=f"Company domain: {domain}\n\nSearch snippets:\n{context}",
        tool_name="record_leadership",
        tool_description="Record the founders/executives found in the snippets.",
        tracker=tracker,
    )
    return verify_leaders(res.leadership, allowed_li, [], "search")


async def pick_followup_urls(
    llm: LLMClient, tracker: CostTracker, domain: str, candidates: list[tuple[str, str]]
) -> list[str]:
    """Ask the model which still-unfetched same-site URLs are worth opening. URLs outside the list are dropped."""
    listing = "\n".join(f"- {url} | {text}" if text else f"- {url}" for url, text in candidates)
    res = await structured_call(
        llm, NextPagesLLM,
        system=NEXT_PAGE_SYSTEM,
        user=f"Company domain: {domain}\n\nCandidate pages (url | link text):\n{listing}",
        tool_name="choose_pages",
        tool_description="Choose up to two same-site pages to open next.",
        tracker=tracker,
    )
    allowed = {canonical(url): url for url, _ in candidates}
    chosen: list[str] = []
    for url in res.urls:
        match = allowed.get(canonical(url)) if isinstance(url, str) else None
        if match and match not in chosen:
            chosen.append(match)
        if len(chosen) == 2:
            break
    return chosen
