from __future__ import annotations

import re
from urllib.parse import urldefrag, urlparse

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


def normalize_domain(raw: str) -> str:
    d = raw.strip().lower()
    d = re.sub(r"^https?://", "", d)
    d = d.split("/")[0].split("?")[0].split("#")[0]
    if d.startswith("www."):
        d = d[4:]
    return d


def host_of(url: str) -> str:
    h = urlparse(url).netloc.lower()
    return h[4:] if h.startswith("www.") else h


def same_site(a: str, b: str) -> bool:
    return host_of(a) == host_of(b)


def canonical(url: str) -> str:
    """Drop fragment + query and trailing slash so duplicates collapse."""
    url, _ = urldefrag(url)
    p = urlparse(url)
    path = p.path.rstrip("/") or "/"
    return f"{p.scheme}://{p.netloc.lower()}{path}"


LINKEDIN_PERSON_RE = re.compile(r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/in/[^/?#\s\"'<>)\]]+", re.I)
LINKEDIN_COMPANY_RE = re.compile(r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/company/[^/?#\s\"'<>)\]]+", re.I)


def normalize_linkedin(url: str | None) -> str | None:
    if not url:
        return None
    m = LINKEDIN_PERSON_RE.search(url.strip())
    if not m:
        return None
    slug = m.group(0).rsplit("/in/", 1)[1].lower()
    return f"https://www.linkedin.com/in/{slug}"
