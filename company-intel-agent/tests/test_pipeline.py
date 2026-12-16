"""End-to-end orchestration with a fake browser + fake LLM (no network)."""
import asyncio
from contextlib import asynccontextmanager

from intel.browser import FetchResult
from intel.config import Settings
from intel.pipeline import Pipeline

HOME = """<html><title>Acme</title><body><main><h1>Acme</h1><p>Rockets for satellite operators.</p>
<a href="/team">Team</a><a href="/about">About</a></main>
<footer><a href="mailto:hello@acme.com">hi</a></footer></body></html>"""
TEAM = """<html><body><main><h2>Leadership</h2><div><a href="https://linkedin.com/in/jane-doe">Jane Doe</a> CEO</div></main></body></html>"""


class FakeFetcher:
    async def fetch(self, url):
        if "broken.io" in url:
            return FetchResult(url=url, error="timeout after 30000ms")
        if "blocked.io" in url:
            return FetchResult(url=url, status=403, blocked=True, error="bot-blocked (status 403)", html="x")
        if url.endswith("/team"):
            return FetchResult(url=url, final_url=url, status=200, html=TEAM)
        if url.endswith("/crew"):
            return FetchResult(url=url, final_url=url, status=200, html=TEAM)
        if url.endswith("/about"):
            return FetchResult(url=url, status=404, error=None, html="not found")
        if url.endswith("acme.com") or url.endswith("acme.com/"):
            return FetchResult(url=url, final_url=url, status=200, html=HOME)
        return FetchResult(url=url, status=404, html="nope")


class FakeBrowser:
    @asynccontextmanager
    async def session(self):
        yield FakeFetcher()


class FakeLLM:
    def __init__(self, bad_first=False):
        self.calls, self.bad_first = 0, bad_first

    async def call_tool(self, *, system, user, tool_name, tool_description, schema):
        from intel.cost import TokenUsage
        self.calls += 1
        self.tools = getattr(self, "tools", []) + [tool_name]
        if tool_name == "choose_pages":
            return {"urls": ["https://acme.com/crew", "https://evil.com/x"]}, TokenUsage(50, 5)
        if tool_name == "record_leadership":
            return {"leadership": [{"name": "Sam Lee", "title": "CTO", "linkedin_url": None}]}, TokenUsage(50, 5)
        if self.bad_first and self.calls == 1:
            return {"company_overview": "x"}, TokenUsage(10, 1)     # violates schema -> must retry
        return {
            "company_overview": "Acme builds rockets. They serve satellite operators.",
            "target_audience": "Satellite operators",
            "contact_emails": ["hello@acme.com", "invented@acme.com"],   # 2nd one is hallucinated
            "leadership": [{"name": "Jane Doe", "title": "CEO", "linkedin_url": "https://linkedin.com/in/fake-url"}],
            "confidence_score": 0.8, "confidence_rationale": "ok",
        }, TokenUsage(1000, 200)


def settings():
    return Settings(provider="anthropic", model="claude-haiku-4-5", api_key="k", base_url=None, tavily_api_key=None,
                    price_in=None, price_out=None, politeness_delay_s=0, retries=0, max_pages=4)


def run(domains, llm=None):
    p = Pipeline(settings(), FakeBrowser(), llm or FakeLLM(), None)
    return asyncio.run(p.run(domains))


def test_happy_path_and_guardrails():
    r = run(["https://www.Acme.com/"])[0]
    assert r.domain == "www.acme.com" or r.domain == "acme.com"
    r = run(["acme.com"])[0]
    assert r.status == "success"
    assert r.contact_emails == ["hello@acme.com"]                      # hallucinated email dropped
    assert r.leadership[0].name == "Jane Doe"
    assert r.leadership[0].linkedin_url == "https://www.linkedin.com/in/jane-doe"   # fake URL replaced by real page link
    assert r.usage.llm_calls == 1 and r.usage.input_tokens == 1000 and r.usage.estimated_cost_usd == 0.002
    assert 0 < r.data_confidence_score <= 1


def test_schema_retry():
    llm = FakeLLM(bad_first=True)
    r = run(["acme.com"], llm)[0]
    assert r.status == "success" and llm.calls == 2


def test_failures_never_crash_batch():
    results = run(["broken.io", "blocked.io", "acme.com"])
    by = {r.domain: r for r in results}
    assert by["broken.io"].status == "failed" and by["broken.io"].errors
    assert by["blocked.io"].status == "failed"
    assert by["acme.com"].status == "success"


# ---- follow-up step, search enrichment, search-only fallback, HttpBrowser ----
HOME_NO_TEAM = """<html><body><main><h1>Acme</h1><p>Rockets.</p><a href="/crew">Crew</a>
<a href="/login">Login</a></main></body></html>"""


class FakeSearch:
    def __init__(self, results=None):
        self.queries, self.results = [], results or []

    async def search(self, query, tracker, max_results=5):
        self.queries.append(query)
        tracker.add_search()
        return self.results

    async def find_linkedin(self, name, title, domain, tracker):
        tracker.add_search()
        return "https://www.linkedin.com/in/sam-lee-9" if name == "Sam Lee" else None


def test_followup_picks_only_candidate_urls_and_fetches_them():
    class F(FakeFetcher):
        async def fetch(self, url):
            if url.rstrip("/").endswith("acme.com"):
                return FetchResult(url=url, final_url=url, status=200, html=HOME_NO_TEAM)
            if url.endswith("/team"):  # no team page -> no LinkedIn links -> follow-up must trigger
                return FetchResult(url=url, status=404, html="nope")
            return await super().fetch(url)

    class B(FakeBrowser):
        @asynccontextmanager
        async def session(self):
            yield F()

    llm = FakeLLM()
    r = asyncio.run(Pipeline(settings(), B(), llm, None).process_domain("acme.com"))
    assert "choose_pages" in llm.tools
    urls = [p.url for p in r.pages]
    assert "https://acme.com/crew" in urls and not any("evil.com" in u for u in urls)
    assert r.leadership[0].linkedin_url == "https://www.linkedin.com/in/jane-doe"


def test_search_enrichment_adds_leaders_and_linkedin():
    class F(FakeFetcher):
        async def fetch(self, url):
            if url.rstrip("/").endswith("acme.com"):
                return FetchResult(url=url, final_url=url, status=200, html=HOME)
            return FetchResult(url=url, status=404, html="nope")

    class B(FakeBrowser):
        @asynccontextmanager
        async def session(self):
            yield F()

    class NoLeadersLLM(FakeLLM):
        async def call_tool(self, **kw):
            out, u = await super().call_tool(**kw)
            if kw["tool_name"] == "record_company_intel":
                out["leadership"] = []
            return out, u

    search = FakeSearch([{"url": "https://x.com/a", "title": "Sam Lee CTO of Acme", "content": "Sam Lee, CTO"}])
    r = asyncio.run(Pipeline(settings(), B(), NoLeadersLLM(), search).process_domain("acme.com"))
    assert [l.name for l in r.leadership] == ["Sam Lee"]
    assert r.leadership[0].source == "search"
    assert r.leadership[0].linkedin_url == "https://www.linkedin.com/in/sam-lee-9"
    assert r.usage.search_calls == 2


def test_search_only_fallback_caps_confidence():
    search = FakeSearch([{"url": "https://x.com/a", "title": "Broken Inc", "content": "Reach us at sales@broken.io"}])
    r = asyncio.run(Pipeline(settings(), FakeBrowser(), FakeLLM(), search).process_domain("broken.io"))
    assert r.status == "partial" and r.data_confidence_score <= 0.4
    assert any("fell back to search" in e for e in r.errors)


def test_http_browser_fallback_runs_pipeline(monkeypatch):
    from intel.browser import Fetcher, HttpBrowser

    async def fake_static(url):
        return FetchResult(url=url, final_url=url, status=200, html=HOME if url.endswith("acme.com") else TEAM, method="httpx")

    monkeypatch.setattr(Fetcher, "_fetch_static", staticmethod(fake_static))
    r = asyncio.run(Pipeline(settings(), HttpBrowser(settings()), FakeLLM(), None).process_domain("acme.com"))
    assert r.status in ("success", "partial") and r.pages[0].method == "httpx"
