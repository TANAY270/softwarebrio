"""Bonus: web search for LinkedIn lookups and for when the homepage cannot be fetched.

Tavily is used when TAVILY_API_KEY is set. Otherwise DuckDuckGo's public HTML endpoint is used.
"""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Optional, Protocol
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from bs4 import BeautifulSoup

from .cost import CostTracker
from .utils import LINKEDIN_PERSON_RE, USER_AGENT, normalize_linkedin

log = logging.getLogger(__name__)


class WebSearch(Protocol):
    async def search(self, query: str, tracker: CostTracker, max_results: int = 5) -> list[dict]: ...

    async def find_linkedin(
        self, name: str, title: Optional[str], domain: str, tracker: CostTracker
    ) -> Optional[str]: ...


class _SearchBase:
    async def search(self, query: str, tracker: CostTracker, max_results: int = 5) -> list[dict]:
        raise NotImplementedError

    async def find_linkedin(
        self, name: str, title: Optional[str], domain: str, tracker: CostTracker
    ) -> Optional[str]:
        """Return a LinkedIn /in/ URL only when the person's name appears in the result URL or title."""
        parts = [p for p in re.findall(r"[a-z]+", name.lower()) if len(p) > 1]
        if len(parts) < 2:
            return None
        query = " ".join(f"\"{name}\" {title or ''} {domain} site:linkedin.com/in".split())
        for result in await self.search(query, tracker):
            url = normalize_linkedin(result.get("url"))
            if not url:
                continue
            hay = f"{url} {result.get('title', '')}".lower()
            if parts[0] in hay and parts[-1] in hay:
                return url
        return None


class TavilySearch(_SearchBase):
    URL = "https://api.tavily.com/search"

    def __init__(self, api_key: str):
        self.api_key = api_key

    async def search(self, query: str, tracker: CostTracker, max_results: int = 5) -> list[dict]:
        tracker.add_search()
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                response = await client.post(
                    self.URL,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"query": query, "max_results": max_results, "search_depth": "basic"},
                )
            response.raise_for_status()
            return response.json().get("results", [])
        except Exception as e:
            log.warning("Tavily search failed for %r: %s", query, e)
            return []


class DuckDuckGoSearch(_SearchBase):
    async def search(self, query: str, tracker: CostTracker, max_results: int = 5) -> list[dict]:
        tracker.add_search()
        await asyncio.sleep(0.4)
        headers = {"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"}
        endpoints = (
            ("https://html.duckduckgo.com/html/", "post"),
            ("https://lite.duckduckgo.com/lite/", "post"),
        )
        try:
            async with httpx.AsyncClient(timeout=20, follow_redirects=True, headers=headers) as client:
                for url, _method in endpoints:
                    response = await client.post(url, data={"q": query})
                    if response.status_code != 200:
                        continue
                    results = parse_duckduckgo_results(response.text, max_results)
                    if results:
                        return results
        except Exception as e:
            log.warning("DuckDuckGo search failed for %r: %s", query, e)
        return []


def unwrap_duckduckgo_url(href: str) -> str:
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    target = parse_qs(parsed.query).get("uddg", [None])[0]
    if target:
        return unquote(target)
    if parsed.scheme in ("http", "https") and "duckduckgo.com" not in parsed.netloc:
        return href
    return ""


def parse_duckduckgo_results(html: str, limit: int) -> list[dict]:
    soup = BeautifulSoup(html or "", "lxml")
    anchors = soup.select("a.result__a") or soup.select("a.result-link")
    results: list[dict] = []
    for anchor in anchors:
        url = unwrap_duckduckgo_url(anchor.get("href", ""))
        if not url:
            continue
        parent = anchor.find_parent("div", class_="result") or anchor.find_parent("tr")
        snippet = ""
        if parent is not None:
            node = parent.select_one(".result__snippet") or parent.select_one(".result-snippet")
            if node is not None:
                snippet = node.get_text(" ", strip=True)
        results.append({"url": url, "title": anchor.get_text(" ", strip=True), "content": snippet})
        if len(results) >= limit:
            break
    return results


def snippets_to_context(results: list[dict], max_chars: int = 6000) -> str:
    out, total = [], 0
    for result in results:
        block = f"[{result.get('url', '')}] {result.get('title', '')}\n{result.get('content', '')}\n"
        total += len(block)
        if total > max_chars:
            break
        out.append(block)
    return "\n".join(out)


def linkedin_urls_in(text: str) -> set[str]:
    return {normalize_linkedin(match) for match in LINKEDIN_PERSON_RE.findall(text)} - {None}
