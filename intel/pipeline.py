"""Orchestration: crawl -> clean -> extract -> enrich, with per-domain isolation so one failure never stops the run."""
from __future__ import annotations

import asyncio
import logging
import random
import time
from datetime import datetime, timezone
from typing import Optional

from .cleaner import CleanedPage, clean_html, page_from_plain_text
from .config import Settings
from .cost import CostTracker
from .discovery import discover_subpages, internal_links, sitemap_candidates
from .extractor import extract_company, extract_leaders_from_snippets, pick_followup_urls
from .llm import LLMClient
from .schemas import DomainResult, PageInfo
from .search import WebSearch, linkedin_urls_in, snippets_to_context
from .utils import canonical, normalize_domain

log = logging.getLogger(__name__)


def compute_confidence(r: DomainResult, llm_score: float, pages_ok: int, search_only: bool) -> tuple[float, dict]:
    """Blend the LLM's self-estimate with an objective completeness score (LLMs are over-optimistic)."""
    n = len(r.leadership)
    heuristic = 0.0
    heuristic += 0.25 if (r.company_overview and r.target_audience) else (0.10 if r.company_overview else 0.0)
    heuristic += 0.15 if r.contact_emails else 0.0
    heuristic += 0.25 * min(n, 3) / 3
    heuristic += 0.15 * (sum(1 for leader in r.leadership if leader.linkedin_url) / n) if n else 0.0
    heuristic += 0.20 * min(pages_ok, 3) / 3
    score = 0.5 * llm_score + 0.5 * heuristic
    if search_only:
        score = min(score, 0.4)  # no first-party content was retrievable
    return round(max(0.0, min(1.0, score)), 2), {
        "llm_self_estimate": round(llm_score, 2),
        "completeness_heuristic": round(heuristic, 2),
        "pages_fetched_ok": pages_ok,
        "search_only_fallback": search_only,
    }


class Pipeline:
    def __init__(self, settings: Settings, browser, llm: LLMClient, search: Optional[WebSearch]):
        self.s, self.browser, self.llm, self.search = settings, browser, llm, search

    async def run(self, domains: list[str]) -> list[DomainResult]:
        sem = asyncio.Semaphore(self.s.concurrency)

        async def one(domain: str) -> DomainResult:
            async with sem:
                return await self.process_domain(domain)

        return list(await asyncio.gather(*(one(domain) for domain in domains)))

    async def process_domain(self, raw_domain: str) -> DomainResult:
        domain = normalize_domain(raw_domain)
        t0 = time.monotonic()
        tracker = CostTracker(self.s.model, self.s.price_in, self.s.price_out)
        res = DomainResult(domain=domain, scraped_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        try:
            await asyncio.wait_for(self._run(domain, tracker, res), timeout=self.s.domain_timeout_s)
        except asyncio.TimeoutError:
            res.errors.append(f"domain timed out after {self.s.domain_timeout_s}s")
        except Exception as e:  # last line of defence: never let one domain kill the batch
            log.exception("[%s] unexpected failure", domain)
            res.errors.append(f"{type(e).__name__}: {e}")
        res.usage = tracker.snapshot()
        res.duration_seconds = round(time.monotonic() - t0, 1)
        log.info("[%s] %s | conf=%.2f | tokens in/out=%d/%d | cost=%s | %.1fs", domain, res.status,
                 res.data_confidence_score, res.usage.input_tokens, res.usage.output_tokens,
                 res.usage.estimated_cost_usd, res.duration_seconds)
        return res

    async def _run(self, domain: str, tracker: CostTracker, res: DomainResult) -> None:
        cleaned: list[CleanedPage] = []
        async with self.browser.session() as fetcher:
            home, home_info = await self._fetch_homepage(fetcher, domain, res)
            if home is not None:
                try:
                    home_clean = clean_html(home.html, home.final_url or home.url, self.s.max_chars_per_page)
                except Exception as e:
                    home_clean = None
                    res.errors.append(f"cleaner failed on homepage: {type(e).__name__}: {e}")
                if home_clean is not None:
                    cleaned.append(home_clean)
                    if home_info is not None:
                        home_info.raw_chars = home_clean.raw_chars
                        home_info.clean_chars = home_clean.clean_chars
                base = home.final_url or home.url
                extra = await sitemap_candidates(base) if self.s.fetch_sitemap else []
                targets = discover_subpages(base, home.html, self.s.max_pages - 1, extra)
                log.info("[%s] subpages: %s", domain, targets)
                for url in targets:
                    await self._fetch_into(fetcher, url, cleaned, res)
                await self._maybe_follow_up(fetcher, domain, base, home.html, cleaned, res, tracker)

        pages_ok = sum(1 for page in res.pages if page.ok)
        search_only = False
        if not cleaned:
            if not self.search:
                res.errors.append("no page content retrievable and no search backend available")
                return
            cleaned = await self._search_only_pages(domain, tracker, res)
            if not cleaned:
                return
            search_only = True

        raw, emails, leaders, _facts = await extract_company(
            self.llm, tracker, domain, cleaned, self.s, source="search" if search_only else "website"
        )
        res.company_overview, res.target_audience = raw.company_overview, raw.target_audience
        res.contact_emails, res.leadership = emails, leaders
        res.status = "success" if (pages_ok >= 2 and not search_only) else "partial"

        if self.search:
            try:
                await self._enrich_leadership(domain, tracker, res)
            except Exception as e:
                res.errors.append(f"leadership enrichment failed: {type(e).__name__}: {e}")

        res.data_confidence_score, res.confidence_details = compute_confidence(
            res, raw.confidence_score, pages_ok, search_only
        )
        res.confidence_details["llm_rationale"] = raw.confidence_rationale

    async def _fetch_into(self, fetcher, url: str, cleaned: list[CleanedPage], res: DomainResult) -> None:
        await asyncio.sleep(self.s.politeness_delay_s * (0.5 + random.random()))
        try:
            page = await fetcher.fetch(url)
        except Exception as e:
            res.pages.append(PageInfo(url=url, ok=False, error=f"{type(e).__name__}: {e}"))
            res.errors.append(f"{url}: {type(e).__name__}: {e}")
            return
        info = PageInfo(
            url=url, final_url=page.final_url, status=page.status, method=page.method, ok=page.ok, error=page.error
        )
        res.pages.append(info)
        if not page.ok:
            return
        try:
            cleaned_page = clean_html(page.html, page.final_url or url, self.s.max_chars_per_page)
        except Exception as e:
            info.error = f"cleaner failed: {type(e).__name__}: {e}"
            res.errors.append(f"{url}: cleaner failed: {e}")
            return
        info.raw_chars, info.clean_chars = cleaned_page.raw_chars, cleaned_page.clean_chars
        if cleaned_page.markdown or cleaned_page.emails or cleaned_page.linkedin_people:
            cleaned.append(cleaned_page)

    async def _maybe_follow_up(self, fetcher, domain, base, html, cleaned, res, tracker) -> None:
        """If the first pass found no LinkedIn profiles, let the model pick up to two more same-site pages."""
        if any(page.linkedin_people for page in cleaned):
            return
        fetched = {canonical(page.url) for page in res.pages}
        fetched.update(canonical(page.url) for page in cleaned)
        candidates = [(url, text) for url, text in internal_links(base, html) if canonical(url) not in fetched][:20]
        if not candidates:
            return
        try:
            picks = await pick_followup_urls(self.llm, tracker, domain, candidates)
        except Exception as e:
            res.errors.append(f"follow-up page selection failed: {type(e).__name__}: {e}")
            return
        if not picks:
            return
        log.info("[%s] follow-up pages: %s", domain, picks)
        for url in picks[:2]:
            await self._fetch_into(fetcher, url, cleaned, res)

    async def _fetch_homepage(self, fetcher, domain: str, res: DomainResult):
        """Try https, www., then http. Returns (FetchResult, PageInfo) or (None, None)."""
        bases = [f"https://{domain}", f"https://www.{domain}", f"http://{domain}"]
        if domain.startswith("www."):
            bases = [f"https://{domain}", f"http://{domain}"]
        for url in bases:
            page = await fetcher.fetch(url)
            info = PageInfo(
                url=url, final_url=page.final_url, status=page.status, method=page.method, ok=page.ok, error=page.error
            )
            res.pages.append(info)
            if page.ok:
                return page, info
            res.errors.append(f"homepage {url}: {page.error or f'HTTP {page.status}'}")
        return None, None

    async def _search_only_pages(self, domain: str, tracker: CostTracker, res: DomainResult) -> list[CleanedPage]:
        """Homepage unreachable/blocked -> build minimal context from search snippets instead of failing outright."""
        if self.search is None:
            res.errors.append("search fallback unavailable")
            return []
        results = await self.search.search(f"{domain} company overview what do they do", tracker)
        if not results:
            res.errors.append("search fallback returned no results")
            return []
        text = snippets_to_context(results)
        if not text.strip():
            res.errors.append("search fallback returned no usable snippets")
            return []
        res.errors.append("homepage unreachable; fell back to search-engine snippets (confidence capped)")
        page = page_from_plain_text(f"search:{domain}", "Search snippets", text)
        # Snippet LinkedIn URLs are also accepted when the model copies one that belongs to a named leader.
        for url in linkedin_urls_in(text):
            if url not in {person["url"] for person in page.linkedin_people}:
                page.linkedin_people.append({"url": url, "text": "", "context": ""})
        return [page]

    async def _enrich_leadership(self, domain: str, tracker: CostTracker, res: DomainResult) -> None:
        if self.search is None:
            return
        if not res.leadership:
            results = await self.search.search(f"{domain} company founders CEO leadership team", tracker)
            if results:
                context = snippets_to_context(results)
                res.leadership = await extract_leaders_from_snippets(
                    self.llm, tracker, domain, context, linkedin_urls_in(context)
                )
        for leader in res.leadership[:5]:  # cap search spend per domain
            if not leader.linkedin_url:
                url = await self.search.find_linkedin(leader.name, leader.title, domain, tracker)
                if url:
                    leader.linkedin_url = url
