from intel.cleaner import clean_html
from intel.discovery import discover_subpages, score_url

HTML = """
<html><head><title>Acme Inc</title><meta name="description" content="Acme builds rockets">
<style>.x{color:red}</style><script>var a=1;</script>
<script type="application/ld+json">{"@type":"Organization","name":"Acme","sameAs":["https://x.com/acme"]}</script></head>
<body>
<header><nav><a href="/about">About</a><a href="/pricing">Pricing</a><a href="/team">Our team</a></nav></header>
<main><h1>Rockets for everyone</h1><p>We build reusable rockets for satellite operators.</p>
<svg><path d="M0"/></svg>
<div class="card"><a href="https://www.linkedin.com/in/jane-doe-123/?utm=1">Jane Doe</a> CEO &amp; Founder</div></main>
<footer>Mail us: support@acme.com or sales [at] acme [dot] com
<a href="mailto:press@acme.com?subject=hi">press</a> <img src="logo@2x.png">
<a href="/blog/post-1">Blog</a><a href="/contact-us">Contact</a><a href="/docs/intro">Docs</a></footer>
</body></html>"""


def test_cleaner_strips_noise_keeps_content():
    p = clean_html(HTML, "https://acme.com")
    assert "Rockets for everyone" in p.markdown
    assert "var a=1" not in p.markdown and "color:red" not in p.markdown and "<svg" not in p.markdown
    assert "Pricing" not in p.markdown            # nav boilerplate removed
    assert p.title == "Acme Inc" and p.meta_description == "Acme builds rockets"
    assert "Organization" in p.jsonld
    assert p.clean_chars < p.raw_chars


def test_cleaner_facts_come_from_full_dom():
    p = clean_html(HTML, "https://acme.com")
    assert {"support@acme.com", "sales@acme.com", "press@acme.com"} <= set(p.emails)
    assert not any(e.endswith(".png") for e in p.emails)
    assert p.linkedin_people[0]["url"] == "https://www.linkedin.com/in/jane-doe-123"
    assert "Jane Doe" in p.linkedin_people[0]["context"]


def test_score_url():
    assert score_url("https://acme.com/team")[0] == "team"
    assert score_url("https://acme.com/about-us")[0] == "about"
    assert score_url("https://acme.com/blog/about-us") is None
    assert score_url("https://acme.com/docs/pricing") is None
    assert score_url("https://acme.com/logo.png") is None


def test_discovery_picks_by_category_and_probes_gaps():
    urls = discover_subpages("https://acme.com", HTML, max_pages=5)
    assert "https://acme.com/team" in urls and "https://acme.com/about" in urls
    assert "https://acme.com/pricing" in urls and "https://acme.com/contact-us" in urls
    assert not any("/blog" in u or "/docs" in u for u in urls)


def test_inline_refs_removes_defs():
    from intel.llm import inline_refs
    from intel.schemas import CompanyIntelLLM

    raw = CompanyIntelLLM.model_json_schema()
    assert "$defs" in raw
    flat = inline_refs(raw)
    assert "$defs" not in flat and "$ref" not in str(flat)
    assert "name" in flat["properties"]["leadership"]["items"]["properties"]


def test_ddg_parser_unwraps_redirects():
    from intel.search import parse_ddg_html

    html = """<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.linkedin.com%2Fin%2Fjane-doe&rut=x">Jane Doe - CEO</a>
    <a class="result__snippet">Jane leads Acme</a></div>"""
    r = parse_ddg_html(html)
    assert r == [{"url": "https://www.linkedin.com/in/jane-doe", "title": "Jane Doe - CEO", "content": "Jane leads Acme"}]


def test_candidate_links_exclude_tried_and_junk():
    from intel.discovery import list_candidate_links

    html = '<a href="/investors">Investors</a><a href="/login">Login</a><a href="/team">Team</a><a href="https://other.com/x">x</a>'
    got = dict(list_candidate_links("https://acme.com", html, exclude=["https://acme.com/team"]))
    assert list(got) == ["https://acme.com/investors"]


def test_provider_settings(monkeypatch):
    from intel.config import load_settings

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://box:11434/v1")
    s = load_settings(provider="ollama")
    assert s.base_url == "http://box:11434/v1" and s.api_key and s.price_in == 0.0
    assert load_settings(provider="together").base_url == "https://api.together.xyz/v1"
