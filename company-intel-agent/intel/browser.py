"""Step 1a: headless-browser fetching (Playwright) with httpx fallback and bot-block detection."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Optional

import httpx
from playwright.async_api import TimeoutError as PWTimeout
from playwright.async_api import async_playwright

from .config import Settings

log = logging.getLogger(__name__)

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
BLOCKED_RESOURCES = {"image", "media", "font"}  # not needed for text; saves bandwidth/time
BLOCK_MARKERS = (
    "just a moment", "attention required", "access denied", "verify you are human",
    "are you a robot", "captcha", "request blocked", "pardon our interruption",
    "enable javascript and cookies to continue",
)


@dataclass
class FetchResult:
    url: str
    final_url: Optional[str] = None
    status: Optional[int] = None
    html: str = ""
    method: str = "playwright"
    error: Optional[str] = None
    blocked: bool = False

    @property
    def ok(self) -> bool:
        return (
            self.error is None and not self.blocked and bool(self.html)
            and self.status is not None and self.status < 400
        )


def looks_blocked(status: Optional[int], html: str) -> bool:
    if status in (401, 403, 429, 503):
        return True
    head = html[:15000].lower()
    return len(html) < 15000 and any(m in head for m in BLOCK_MARKERS)


class Fetcher:
    """One per domain (own browser context / cookies)."""

    def __init__(self, context, settings: Settings):
        self.context = context
        self.settings = settings

    async def fetch(self, url: str) -> FetchResult:
        last = FetchResult(url=url, error="not attempted")
        for attempt in range(self.settings.retries + 1):
            last = await self._fetch_playwright(url)
            retryable = last.error is not None or (last.status is not None and last.status >= 500 and not last.blocked)
            if last.ok or last.status in (404, 410) or not retryable:
                break
            await asyncio.sleep(1.5 * (attempt + 1))
        if last.ok or last.status in (404, 410):
            return last
        # Fallback: plain HTTP request (different fingerprint; works for static/SSR pages)
        static = await self._fetch_static(url)
        if static.ok:
            log.info("httpx fallback succeeded for %s", url)
            return static
        return last if last.status is not None else static

    async def _fetch_playwright(self, url: str) -> FetchResult:
        res = FetchResult(url=url)
        page = await self.context.new_page()
        try:
            resp = await page.goto(url, wait_until="domcontentloaded", timeout=self.settings.page_timeout_ms)
            try:  # best-effort: let XHR-driven content settle, never fail on this
                await page.wait_for_load_state("networkidle", timeout=6000)
            except PWTimeout:
                pass
            await self._scroll(page)
            res.html = await page.content()
            res.final_url = page.url
            res.status = resp.status if resp else None
            res.blocked = looks_blocked(res.status, res.html)
            if res.blocked:
                res.error = f"bot-blocked (status {res.status})"
        except PWTimeout:
            res.error = f"timeout after {self.settings.page_timeout_ms}ms"
        except Exception as e:  # DNS errors, TLS errors, crashes, ...
            res.error = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
        finally:
            try:
                await page.close()
            except Exception:
                pass
        return res

    @staticmethod
    async def _scroll(page) -> None:
        """Trigger lazy-loaded sections."""
        try:
            await page.evaluate(
                """async () => {
                    const h = document.body ? document.body.scrollHeight : 0;
                    for (let y = 0; y < Math.min(h, 6000); y += 800) {
                        window.scrollTo(0, y);
                        await new Promise(r => setTimeout(r, 200));
                    }
                    window.scrollTo(0, 0);
                }"""
            )
        except Exception:
            pass

    @staticmethod
    async def _fetch_static(url: str) -> FetchResult:
        res = FetchResult(url=url, method="httpx")
        try:
            async with httpx.AsyncClient(
                follow_redirects=True, timeout=15, verify=False,
                headers={"User-Agent": UA, "Accept": "text/html,application/xhtml+xml", "Accept-Language": "en-US,en;q=0.9"},
            ) as client:
                r = await client.get(url)
            res.status, res.final_url = r.status_code, str(r.url)
            if "html" not in r.headers.get("content-type", "html"):
                res.error = f"non-HTML content-type: {r.headers.get('content-type')}"
                return res
            res.html = r.text
            res.blocked = looks_blocked(res.status, res.html)
            if res.blocked:
                res.error = f"bot-blocked (status {res.status})"
        except Exception as e:
            res.error = f"{type(e).__name__}: {str(e)[:200]}"
        return res


class BrowserManager:
    """Owns the single Chromium process shared by all domains."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._pw = None
        self._browser = None

    async def __aenter__(self) -> "BrowserManager":
        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(
            headless=self.settings.headless,
            args=["--disable-blink-features=AutomationControlled"],
        )
        return self

    async def __aexit__(self, *exc) -> None:
        if self._browser:
            await self._browser.close()
        if self._pw:
            await self._pw.stop()

    @asynccontextmanager
    async def session(self):
        ctx = await self._browser.new_context(
            user_agent=UA, viewport={"width": 1366, "height": 900},
            locale="en-US", ignore_https_errors=True,
        )

        async def route(r):
            if r.request.resource_type in BLOCKED_RESOURCES:
                await r.abort()
            else:
                await r.continue_()

        await ctx.route("**/*", route)
        try:
            yield Fetcher(ctx, self.settings)
        finally:
            await ctx.close()


class HttpFetcher:
    """Plain-HTTP fetcher with the same interface as Fetcher (no JS rendering)."""

    def __init__(self, settings: Settings):
        self.settings = settings

    async def fetch(self, url: str) -> FetchResult:
        res = await Fetcher._fetch_static(url)
        for attempt in range(self.settings.retries):
            if res.ok or res.status in (404, 410) or res.blocked:
                break
            await asyncio.sleep(1.5 * (attempt + 1))
            res = await Fetcher._fetch_static(url)
        return res


class HttpBrowser:
    """Drop-in for BrowserManager when Chromium cannot start. JS-rendered content will be missing."""

    def __init__(self, settings: Optional[Settings] = None):
        from .config import load_settings

        self.settings = settings or load_settings()

    @asynccontextmanager
    async def session(self):
        yield HttpFetcher(self.settings)
