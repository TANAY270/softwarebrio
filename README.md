# Company intelligence agent

Python pipeline that takes company domains, opens their public sites in a headless browser, and returns structured lead data: a two-sentence overview, ideal customer, public emails, leadership (with LinkedIn URLs when they can be tied to a person), a confidence score, and per-domain token cost.

Default targets: `postman.com`, `supabase.com`, `vapi.ai`.

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv
```

Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m playwright install chromium
copy .env.example .env
```

macOS / Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium
cp .env.example .env
```

Edit `.env` and set one provider key. `LLM_PROVIDER` chooses the client:

| `LLM_PROVIDER` | Key variable | Default model |
| --- | --- | --- |
| `anthropic` | `ANTHROPIC_API_KEY` | `claude-haiku-4-5` |
| `openai` | `OPENAI_API_KEY` | `gpt-4o-mini` |
| `gemini` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | `gemini-2.5-flash` |
| `groq` | `GROQ_API_KEY` | `openai/gpt-oss-120b` |
| `together` | `TOGETHER_API_KEY` | `meta-llama/Llama-3.3-70B-Instruct-Turbo` |
| `ollama` | none (local) | `llama3.1` |

Override the model with `LLM_MODEL`. It has to support tool calling. For a model that is not in the built-in price table, set `LLM_PRICE_IN_PER_MTOK` and `LLM_PRICE_OUT_PER_MTOK` (USD per 1M tokens) so cost estimates are filled in.

`TAVILY_API_KEY` is optional. Without it, public LinkedIn lookup uses DuckDuckGo.

## Run

```bash
python main.py
python main.py -d stripe.com notion.so
python main.py -i domains.txt -o output/custom.json
python main.py --provider groq --model openai/gpt-oss-120b -v
```

`domains.txt` is one domain per line. Lines starting with `#` are ignored.

The run writes `output.json`. One bad domain is recorded as `failed` or `partial` and the rest of the batch continues.

## Output

`output.json` has a `run` object (provider, model, timing, token totals) and a `results` array. Each result includes:

- `company_overview` — two sentences on what the company does
- `target_audience` — who the product is for
- `contact_emails` — public addresses that actually appeared on the page or in search snippets
- `leadership` — `name`, `title`, `linkedin_url`, and `source` (`website` or `search`)
- `data_confidence_score` — 0.0 to 1.0, blending the model's self-score with how complete the record is
- `pages` — URL, HTTP status, fetch method, and raw vs cleaned character counts
- `usage` — LLM calls, search calls, token counts, estimated USD
- `errors` — timeouts, 404s, bot blocks, and other non-fatal problems

Emails and LinkedIn URLs the model invents are dropped. A LinkedIn URL is kept only when that exact URL was on the page or in a search result and it matches the person.

## Bonus Features

- **Search Integration (`intel/search.py`, `intel/pipeline.py`):** Uses Tavily (`TAVILY_API_KEY`) or falls back to DuckDuckGo (`html.duckduckgo.com` / `lite.duckduckgo.com`) when `TAVILY_API_KEY` is unset. If leadership or LinkedIn URLs are missing after website scraping, `_enrich_leadership()` searches for company leadership and runs `site:linkedin.com/in` lookups for up to 5 leaders, accepting URLs only when the person's first and last name match the result URL or title. Also powers snippet fallback (`_search_only_pages()`) when a homepage cannot be reached.
- **Custom Dynamic Navigation & Tool-Calling Loops (`intel/pipeline.py`, `intel/extractor.py`, `intel/llm.py`):** Uses custom forced tool-calling loops (without external frameworks such as LangGraph or Browser-Use). When the initial crawl finds no LinkedIn profiles, `_maybe_follow_up()` lets the LLM pick up to 2 additional same-site homepage links via `choose_pages` (`NextPagesLLM`), dropping any URL outside the allowed candidate list. `structured_call()` also retries schema/JSON errors with Pydantic validation feedback, and `extract_company()` halves context size and retries on `413`/TPM limit errors.
- **Per-Domain Token & Cost Tracking (`intel/cost.py`, `intel/config.py`):** `CostTracker` logs `llm_calls`, `search_calls`, `input_tokens`, `output_tokens`, and `estimated_cost_usd` per scraped domain (written under `usage` in `output.json`) and sums run-wide totals under `run.totals`. Costs are calculated from `PRICING_PER_MTOK` or custom `LLM_PRICE_IN_PER_MTOK` / `LLM_PRICE_OUT_PER_MTOK` values (`null` if pricing is not configured for the active model).

## How it works

1. **Fetch.** Playwright (Chromium) loads the homepage, waits for the document plus a short network-idle window, and scrolls so lazy sections render. `https://`, `www.`, and `http://` are tried in that order. If Chromium cannot start, the same pipeline retries with plain HTTP.
2. **Discover.** Links are scored into team, about, contact, and pricing. One page per category is preferred, then `/team`, `/about`, `/contact`, and `/pricing` are probed when a category is missing. A plain `/sitemap.xml` urlset is read when it exists. Blog, docs, login, and careers paths are skipped.
3. **Follow up.** If those pages contain no LinkedIn profile links, one tool call picks up to two more URLs from the homepage. Anything outside that candidate list is ignored.
4. **Clean.** Scripts, styles, SVGs, nav, and cookie banners are removed. The remaining main content is markdown, capped per page and again across the domain. Emails (including `mailto:`, Cloudflare obfuscation, and `name [at] company [dot] com`) and LinkedIn URLs are pulled from the full DOM before boilerplate is stripped, and passed to the model as a fact list.
5. **Extract.** The model must call a tool whose arguments are validated with Pydantic. A schema miss is retried once with the validation error. Nested `$ref`s are inlined so Groq, Together, and Ollama accept the schema.
6. **Enrich.** When leadership or a LinkedIn URL is still missing, the search backend looks it up. A profile URL is kept only when the person's first and last name appear in the result URL or title.
7. **Fall back.** If every homepage attempt fails (timeout, 404, bot wall), search snippets are used instead and the confidence score is capped at 0.40.

Per page, a timeout or 5xx is retried, then an HTTP fetch is tried. 404 and 410 are recorded and skipped. Each domain has its own timeout and its own `try/except`, so one failure cannot abort the batch.

## Tests

```bash
pytest
```

The tests use a fake browser and a fake model. They do not call the network.

## Layout

```
main.py            CLI
intel/browser.py   Playwright + HTTP fallback
intel/discovery.py subpage selection
intel/cleaner.py   HTML -> markdown and facts
intel/extractor.py prompts, verification
intel/llm.py       Anthropic and OpenAI-compatible tool calling
intel/search.py    Tavily and DuckDuckGo
intel/pipeline.py  per-domain orchestration
intel/cost.py      token and USD accounting
intel/schemas.py   Pydantic models
```
