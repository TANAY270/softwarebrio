from intel.cleaner import clean_html, page_from_plain_text
from intel.discovery import discover_subpages, internal_links, score_url
from intel.search import unwrap_duckduckgo_url
from intel.utils import normalize_domain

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
    assert score_url("https://acme.com/company/careers") is None
    assert score_url("https://acme.com/logo.png") is None


def test_discovery_picks_by_category_and_probes_gaps():
    urls = discover_subpages("https://acme.com", HTML, max_pages=5)
    assert "https://acme.com/team" in urls and "https://acme.com/about" in urls
    assert "https://acme.com/pricing" in urls and "https://acme.com/contact-us" in urls
    assert not any("/blog" in u or "/docs" in u for u in urls)


def test_internal_links_skip_docs_and_blog():
    urls = [url for url, _text in internal_links("https://acme.com", HTML)]
    assert "https://acme.com/contact-us" in urls and "https://acme.com/team" in urls
    assert not any("/blog" in url or "/docs" in url for url in urls)


def test_plain_text_page_pulls_emails_and_linkedin():
    page = page_from_plain_text(
        "search:acme.com", "snippets",
        "Mail hello@acme.com. Profile https://www.linkedin.com/in/jane-doe",
    )
    assert page.emails == ["hello@acme.com"]
    assert page.linkedin_people[0]["url"] == "https://www.linkedin.com/in/jane-doe"


def test_normalize_domain_and_duckduckgo_redirect():
    assert normalize_domain("https://www.Postman.com/about") == "postman.com"
    assert normalize_domain("Vapi.ai") == "vapi.ai"
    assert unwrap_duckduckgo_url(
        "https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fabout&rut=1"
    ) == "https://example.com/about"
