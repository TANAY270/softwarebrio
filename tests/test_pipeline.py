"""End-to-end orchestration with a fake browser + fake LLM (no network)."""
import asyncio
from contextlib import asynccontextmanager

from intel.browser import FetchResult
from intel.config import Settings
from intel.cost import resolve_prices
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
                    price_in=None, price_out=None, politeness_delay_s=0, retries=0, max_pages=4, fetch_sitemap=False)


def run(domains, llm=None):
    p = Pipeline(settings(), FakeBrowser(), llm or FakeLLM(), None)
    return asyncio.run(p.run(domains))


def test_happy_path_and_guardrails():
    assert run(["https://www.Acme.com/"])[0].domain == "acme.com"
    r = run(["acme.com"])[0]
    assert r.status == "success"
    assert r.contact_emails == ["hello@acme.com"]                      # hallucinated email dropped
    assert r.leadership[0].name == "Jane Doe"
    assert r.leadership[0].linkedin_url == "https://www.linkedin.com/in/jane-doe"   # fake URL replaced by real page link
    price_in, price_out = resolve_prices("claude-haiku-4-5", None, None)
    assert r.usage.llm_calls == 1 and r.usage.input_tokens == 1000
    assert r.usage.estimated_cost_usd == round((1000 * price_in + 200 * price_out) / 1_000_000, 6)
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


class FakeSearch:
    async def search(self, query, tracker, max_results=5):
        tracker.add_search()
        return [{
            "url": "https://www.linkedin.com/in/ada-lovelace",
            "title": "Ada Lovelace - CEO",
            "content": "Ada Lovelace is CEO of the company.",
        }]

    async def find_linkedin(self, name, title, domain, tracker):
        tracker.add_search()
        return None


def test_search_fallback_when_site_is_blocked():
    pipeline = Pipeline(settings(), FakeBrowser(), FakeLLM(), FakeSearch())
    result = asyncio.run(pipeline.run(["blocked.io"]))[0]
    assert result.status == "partial"
    assert result.company_overview
    assert result.leadership[0].name == "Jane Doe"
    assert result.leadership[0].source == "search"
    assert result.leadership[0].linkedin_url is None
    assert any("fell back" in err for err in result.errors)
    assert result.usage.search_calls >= 1
    assert 0 < result.data_confidence_score <= 0.4


class TooLargeOnceLLM(FakeLLM):
    async def call_tool(self, *, system, user, tool_name, tool_description, schema):
        if self.calls == 0:
            self.calls += 1
            raise RuntimeError("Error code: 413 - Request too large (rate_limit_exceeded)")
        return await super().call_tool(
            system=system, user=user, tool_name=tool_name, tool_description=tool_description, schema=schema
        )


def test_context_shrink_retry_on_413():
    llm = TooLargeOnceLLM()
    result = run(["acme.com"], llm)[0]
    assert result.status == "success"
    assert llm.calls == 2
