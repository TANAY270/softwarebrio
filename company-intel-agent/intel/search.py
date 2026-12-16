"""Web-search backends for LinkedIn lookups and leadership fallback: Tavily (API key) or DuckDuckGo (no key)."""
from __future__ import annotations

import logging
import re
from typing import Optional
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from bs4 import BeautifulSoup

from .cost import CostTracker
from .utils import LINKEDIN_PERSON_RE, normalize_linkedin

log = logging.getLogger(__name__)

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


class SearchBackend:
    """Subclasses implement `search`; LinkedIn lookup is shared."""

    async def search(self, query: str, tracker: CostTracker, max_results: int = 5) -> list[dict]:
        raise NotImplementedError

    async def find_linkedin(self, name: str, title: Optional[str], domain: str, tracker: CostTracker) -> Optional[str]:
        """Return a LinkedIn /in/ URL only if the person's first AND last name appear in the result URL or title."""
        parts = [p for p in re.findall(r"[a-z]+", name.lower()) if len(p) > 1]
        if len(parts) < 2:
            return None
        for r in await self.search(f"{name} {title or ''} {domain} site:linkedin.com/in", tracker):
            url = normalize_linkedin(r.get("url"))
            if not url:
                continue
            hay = (url + " " + r.get("title", "")).lower()
            if parts[0] in hay and parts[-1] in hay:
                return url
        return None


class TavilySearch(SearchBackend):
    URL = "https://api.tavily.com/search"

    def __init__(self, api_key: str):
        self.api_key = api_key

    async def search(self, query: str, tracker: CostTracker, max_results: int = 5) -> list[dict]:
        try:
            async with httpx.AsyncClient(timeout=20) as c:
                r = await c.post(
                    self.URL,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"query": query, "max_results": max_results, "search_depth": "basic"},
                )
            tracker.add_search()
            r.raise_for_status()
            return r.json().get("results", [])
        except Exception as e:
            log.warning("tavily search failed for %r: %s", query, e)
            return []


def parse_ddg_html(html: str, max_results: int = 5) -> list[dict]:
    """Parse html.duckduckgo.com result markup into [{url, title, content}]."""
    soup = BeautifulSoup(html, "lxml")
    out: list[dict] = []
    for res in soup.select("div.result"):
        a = res.select_one("a.result__a")
        if not a or not a.get("href"):
            continue
        href = a["href"]
        if "uddg=" in href:  # DDG wraps targets in a redirect: //duckduckgo.com/l/?uddg=<encoded-url>
            qs = parse_qs(urlparse(href if href.startswith("http") else "https:" + href).query)
            href = unquote(qs.get("uddg", [href])[0])
        snip = res.select_one(".result__snippet")
        out.append({
            "url": href,
            "title": a.get_text(" ", strip=True),
            "content": snip.get_text(" ", strip=True) if snip else "",
        })
        if len(out) >= max_results:
            break
    return out


class DuckDuckGoSearch(SearchBackend):
    """Keyless fallback. DDG rate-limits/captchas aggressively, so failures just return no results."""

    URL = "https://html.duckduckgo.com/html/"

    async def search(self, query: str, tracker: CostTracker, max_results: int = 5) -> list[dict]:
        try:
            async with httpx.AsyncClient(timeout=20, follow_redirects=True, headers={"User-Agent": UA}) as c:
                r = await c.post(self.URL, data={"q": query})
            tracker.add_search()
            if r.status_code != 200:
                log.warning("duckduckgo returned HTTP %s for %r", r.status_code, query)
                return []
            return parse_ddg_html(r.text, max_results)
        except Exception as e:
            log.warning("duckduckgo search failed for %r: %s", query, e)
            return []


def snippets_to_context(results: list[dict], max_chars: int = 6000) -> str:
    out, total = [], 0
    for r in results:
        block = f"[{r.get('url','')}] {r.get('title','')}\n{r.get('content','')}\n"
        total += len(block)
        if total > max_chars:
            break
        out.append(block)
    return "\n".join(out)


def linkedin_urls_in(text: str) -> set[str]:
    return {normalize_linkedin(m) for m in LINKEDIN_PERSON_RE.findall(text)} - {None}
