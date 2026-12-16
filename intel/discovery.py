"""Step 1b: discover relevant subpages (about/team/contact/pricing...) from homepage links + sitemap."""
from __future__ import annotations

import logging
import re
from typing import Iterable, Optional
from urllib.parse import urljoin, urlparse

# pyrefly: ignore[missing-import]
import httpx
# pyrefly: ignore[missing-import]
from bs4 import BeautifulSoup

from .utils import USER_AGENT, canonical, same_site

log = logging.getLogger(__name__)

# category -> keywords (earlier = stronger). Category order = selection priority.
CATEGORIES = {
    "team": ["team", "leadership", "founders", "people", "management", "executives", "who-we-are"],
    "about": ["about", "company", "our-story", "mission", "story"],
    "contact": ["contact", "get-in-touch", "support"],
    "pricing": ["pricing", "plans"],
}
FALLBACK_PATH = {"team": "/team", "about": "/about", "contact": "/contact", "pricing": "/pricing"}
SKIP_FIRST_SEGMENT = {
    "blog", "docs", "doc", "changelog", "news", "legal", "privacy", "terms", "login", "signin",
    "sign-in", "signup", "sign-up", "download", "downloads", "careers", "jobs", "api", "cdn-cgi",
    "solutions", "use-cases", "custom-agents", "templates", "customers", "events", "webinars",
}
SKIP_EXT = (".pdf", ".png", ".jpg", ".jpeg", ".svg", ".gif", ".zip", ".xml", ".json", ".mp4", ".css", ".js")


def score_url(url: str, anchor_text: str = "") -> Optional[tuple[str, float]]:
    """Return (category, score) if the URL looks like a useful page, else None."""
    path = urlparse(url).path.lower().strip("/")
    if not path or path.endswith(SKIP_EXT):
        return None
    segs = path.split("/")
    if len(segs) > 2 or any(seg in SKIP_FIRST_SEGMENT for seg in segs):
        return None
    text = anchor_text.strip().lower()
    best: Optional[tuple[str, float]] = None
    for cat, kws in CATEGORIES.items():
        for i, kw in enumerate(kws):
            exact_seg = any(s == kw for s in segs)
            token_seg = any(kw in s.split("-") for s in segs)
            in_path = any(kw in s for s in segs)
            in_text = len(text) < 40 and bool(re.search(rf"\b{re.escape(kw)}\b", text))
            if exact_seg or token_seg or in_path or in_text:
                path_pts = 14 if exact_seg else (11 if token_seg else (8 if in_path else 5))
                sc = path_pts - len(segs) - i * 0.1
                if best is None or sc > best[1]:
                    best = (cat, sc)
    return best


def discover_subpages(base_url: str, html: str, max_pages: int, extra_urls: Iterable[str] = ()) -> list[str]:
    """Pick up to `max_pages` subpage URLs, covering each category before filling by score."""
    cands: dict[str, tuple[str, float]] = {}

    def consider(url: str, text: str = "") -> None:
        if not same_site(url, base_url) or not url.startswith("http"):
            return
        url = canonical(url)
        s = score_url(url, text)
        if s and (url not in cands or s[1] > cands[url][1]):
            cands[url] = s

    soup = BeautifulSoup(html or "", "lxml")
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith(("mailto:", "tel:", "javascript:", "#")):
            continue
        consider(urljoin(base_url, href), a.get_text(" ", strip=True))
    for u in extra_urls:
        consider(u)

    chosen: list[str] = []
    ranked = sorted(cands.items(), key=lambda kv: -kv[1][1])
    for cat in CATEGORIES:  # best page per category first
        for url, (c, _) in ranked:
            if c == cat and url not in chosen:
                chosen.append(url)
                break
    for url, _ in ranked:  # then fill by score
        if len(chosen) >= max_pages:
            break
        if url not in chosen:
            chosen.append(url)

    # Probe conventional paths for categories we found nothing for (cheap; 404s are tolerated).
    found_cats = {cands[u][0] for u in chosen}
    root = f"{urlparse(base_url).scheme}://{urlparse(base_url).netloc}"
    for cat, path in FALLBACK_PATH.items():
        if cat not in found_cats and len(chosen) < max_pages:
            chosen.append(canonical(root + path))
    return chosen[:max_pages]


async def sitemap_candidates(base_url: str, limit: int = 3000) -> list[str]:
    """Best-effort: read /sitemap.xml (plain urlset only) and keep URLs that look useful."""
    p = urlparse(base_url)
    url = f"{p.scheme}://{p.netloc}/sitemap.xml"
    try:
        async with httpx.AsyncClient(
            follow_redirects=True, timeout=8, verify=False, headers={"User-Agent": USER_AGENT}
        ) as c:
            r = await c.get(url)
        if r.status_code != 200 or "<urlset" not in r.text:
            return []
        locs = re.findall(r"<loc>\s*(.*?)\s*</loc>", r.text)[:limit]
        return [u for u in locs if score_url(u)]
    except Exception as e:
        log.debug("sitemap fetch failed for %s: %s", url, e)
        return []


def internal_links(base_url: str, html: str, limit: int = 30) -> list[tuple[str, str]]:
    """Same-site links discovery did not have to keep, for the follow-up page picker."""
    soup = BeautifulSoup(html or "", "lxml")
    base_c = canonical(base_url)
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith(("mailto:", "tel:", "javascript:", "#")):
            continue
        url = canonical(urljoin(base_url, href))
        if not url.startswith("http") or not same_site(url, base_url) or url == base_c or url in seen:
            continue
        path = urlparse(url).path.lower()
        if path.endswith(SKIP_EXT):
            continue
        segs = [s for s in path.strip("/").split("/") if s]
        if not segs or len(segs) > 3 or any(seg in SKIP_FIRST_SEGMENT for seg in segs):
            continue
        seen.add(url)
        out.append((url, a.get_text(" ", strip=True)[:80]))
        if len(out) >= limit:
            break
    return out
