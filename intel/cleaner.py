"""Step 2: turn raw rendered HTML into compact markdown + deterministic facts (emails, LinkedIn links)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

# pyrefly: ignore[missing-import]
from bs4 import BeautifulSoup
from markdownify import markdownify as to_md

from .utils import LINKEDIN_COMPANY_RE, LINKEDIN_PERSON_RE, normalize_linkedin

STRIP_TAGS = [
    "script", "style", "svg", "noscript", "iframe", "canvas", "template", "form", "button",
    "video", "audio", "picture", "source", "link", "meta", "img", "input", "select", "textarea",
]
BOILERPLATE_SELECTORS = [
    "nav", "footer", "aside", "[role=navigation]", "[role=contentinfo]",
    "[class*=cookie]", "[id*=cookie]", "[class*=consent]", "[id*=consent]", "[class*=gdpr]",
]
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
JUNK_EMAIL_TLDS = {"png", "jpg", "jpeg", "gif", "svg", "webp", "css", "js", "woff", "woff2", "ico"}
JUNK_EMAIL_DOMAINS = ("sentry.io", "example.com", "wixpress.com", "domain.com", "yourdomain.com", "email.com")
LD_KEEP = ("@type", "name", "description", "email", "telephone", "founder", "founders", "sameAs", "url", "jobTitle", "contactPoint")


@dataclass
class CleanedPage:
    url: str
    title: str = ""
    meta_description: str = ""
    markdown: str = ""
    jsonld: str = ""
    emails: list[str] = field(default_factory=list)
    linkedin_people: list[dict] = field(default_factory=list)   # {url, text, context}
    linkedin_company: list[str] = field(default_factory=list)
    raw_chars: int = 0

    @property
    def clean_chars(self) -> int:
        return len(self.markdown)


def _decode_cfemail(hexstr: str) -> str:
    try:
        b = bytes.fromhex(hexstr)
        return bytes(c ^ b[0] for c in b[1:]).decode()
    except Exception:
        return ""


def extract_emails(soup: BeautifulSoup, html: str) -> list[str]:
    found: list[str] = []
    for a in soup.select("a[href^='mailto:']"):
        found.append(a["href"][7:].split("?")[0])
    for el in soup.select("[data-cfemail]"):  # Cloudflare email obfuscation
        found.append(_decode_cfemail(el["data-cfemail"]))
    text = soup.get_text(" ")
    text = re.sub(r"\s*[\[(]\s*at\s*[\])]\s*", "@", text, flags=re.I)
    text = re.sub(r"\s*[\[(]\s*dot\s*[\])]\s*", ".", text, flags=re.I)
    found += EMAIL_RE.findall(text)
    out: list[str] = []
    for e in found:
        e = e.strip().strip(".,;:").lower()
        if not EMAIL_RE.fullmatch(e):
            continue
        if e.rsplit(".", 1)[-1] in JUNK_EMAIL_TLDS or any(e.endswith(d) for d in JUNK_EMAIL_DOMAINS):
            continue
        if e not in out:
            out.append(e)
    return out


def extract_linkedin(soup: BeautifulSoup) -> tuple[list[dict], list[str]]:
    people: dict[str, dict] = {}
    companies: list[str] = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "linkedin.com/in/" in href.lower():
            url = normalize_linkedin(href)
            if not url or url in people:
                continue
            text = a.get_text(" ", strip=True) or a.get("aria-label", "")
            ctx, node = "", a
            for _ in range(4):  # climb to the enclosing "card" to capture the name/title near the link
                node = node.parent
                if node is None:
                    break
                t = node.get_text(" ", strip=True)
                if 5 < len(t) <= 220:
                    ctx = t
                    break
            people[url] = {"url": url, "text": text[:80], "context": ctx}
        elif "linkedin.com/company/" in href.lower():
            m = LINKEDIN_COMPANY_RE.search(href)
            if m and m.group(0) not in companies:
                companies.append(m.group(0))
    return list(people.values()), companies


def extract_jsonld(soup: BeautifulSoup, limit: int = 1500) -> str:
    keep: list[dict] = []
    for s in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(s.string or "")
        except Exception:
            continue
        items = data.get("@graph", [data]) if isinstance(data, dict) else data
        for it in items if isinstance(items, list) else [items]:
            if isinstance(it, dict) and str(it.get("@type", "")) in (
                "Organization", "Corporation", "LocalBusiness", "Person", "SoftwareApplication", "WebSite"
            ):
                keep.append({k: it[k] for k in LD_KEEP if k in it})
    return json.dumps(keep, ensure_ascii=False)[:limit] if keep else ""


def _tidy(md: str, max_chars: int) -> str:
    md = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", md)           # drop any leftover link targets
    seen: dict[str, int] = {}
    lines: list[str] = []
    for ln in (l.strip() for l in md.splitlines()):
        if not ln:
            if lines and lines[-1] != "":
                lines.append("")
            continue
        if not re.search(r"\w", ln):                              # punctuation-only lines
            continue
        seen[ln] = seen.get(ln, 0) + 1
        if seen[ln] > 2:                                          # repeated marquee / carousel text
            continue
        lines.append(ln)
    out, total = [], 0
    for ln in lines:                                              # truncate on a line boundary
        total += len(ln) + 1
        if total > max_chars:
            break
        out.append(ln)
    return "\n".join(out).strip()


def clean_html(html: str, url: str, max_chars: int = 9000) -> CleanedPage:
    soup = BeautifulSoup(html or "", "lxml")
    page = CleanedPage(url=url, raw_chars=len(html or ""))
    page.title = (soup.title.get_text(strip=True) if soup.title else "")[:200]
    md_tag = soup.find("meta", attrs={"name": "description"}) or soup.find("meta", attrs={"property": "og:description"})
    page.meta_description = (md_tag.get("content", "") if md_tag else "")[:400]

    # Deterministic facts come from the FULL DOM (footers/nav often hold emails + social links).
    page.emails = extract_emails(soup, html)
    page.linkedin_people, page.linkedin_company = extract_linkedin(soup)
    seen_li = {p["url"] for p in page.linkedin_people}
    for match in LINKEDIN_PERSON_RE.findall(html or ""):
        url_n = normalize_linkedin(match)
        if url_n and url_n not in seen_li and len(page.linkedin_people) < 40:
            seen_li.add(url_n)
            page.linkedin_people.append({"url": url_n, "text": "", "context": ""})
    page.jsonld = extract_jsonld(soup)
    for raw in EMAIL_RE.findall(page.jsonld):
        email = raw.strip().strip(".,;:").lower()
        if (
            EMAIL_RE.fullmatch(email)
            and email not in page.emails
            and email.rsplit(".", 1)[-1] not in JUNK_EMAIL_TLDS
            and not any(email.endswith(domain) for domain in JUNK_EMAIL_DOMAINS)
        ):
            page.emails.append(email)

    for t in soup(STRIP_TAGS):
        t.decompose()
    for sel in BOILERPLATE_SELECTORS:
        for el in soup.select(sel):
            el.decompose()
    for hdr in soup.find_all("header"):       # site-nav headers go; hero headers (with an h1) stay
        if not hdr.find("h1"):
            hdr.decompose()

    root = soup.find("main") or soup.body or soup
    page.markdown = _tidy(to_md(str(root), heading_style="ATX", strip=["a"]), max_chars)
    return page


def page_from_plain_text(url: str, title: str, text: str) -> CleanedPage:
    """Build a cleaned page from search snippets (no HTML to strip)."""
    text = text or ""
    page = CleanedPage(url=url, title=title, markdown=text.strip(), raw_chars=len(text))
    for raw in EMAIL_RE.findall(text):
        email = raw.strip().strip(".,;:").lower()
        if (
            EMAIL_RE.fullmatch(email)
            and email not in page.emails
            and email.rsplit(".", 1)[-1] not in JUNK_EMAIL_TLDS
            and not any(email.endswith(domain) for domain in JUNK_EMAIL_DOMAINS)
        ):
            page.emails.append(email)
    seen: set[str] = set()
    for match in LINKEDIN_PERSON_RE.findall(text):
        url_n = normalize_linkedin(match)
        if not url_n or url_n in seen:
            continue
        seen.add(url_n)
        slug = url_n.rsplit("/", 1)[-1]
        idx = text.lower().find(slug)
        ctx = text[max(0, idx - 120): idx + 160].replace("\n", " ") if idx >= 0 else ""
        page.linkedin_people.append({"url": url_n, "text": "", "context": ctx})
    return page
