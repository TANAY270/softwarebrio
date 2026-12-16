"""CLI entrypoint.

    python main.py                       -> runs the 3 assignment targets
    python main.py -d stripe.com ...     -> custom domains
    python main.py -i domains.txt        -> one domain per line
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from intel.browser import BrowserManager, HttpBrowser
from intel.config import load_settings
from intel.llm import make_llm_client
from intel.pipeline import Pipeline
from intel.search import DuckDuckGoSearch, TavilySearch

DEFAULT_TARGETS = ["postman.com", "supabase.com", "vapi.ai"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Autonomous company-intelligence agent")
    ap.add_argument("-d", "--domains", nargs="+", help="company domains (default: the 3 assignment targets)")
    ap.add_argument("-i", "--input", help="text file with one domain per line")
    ap.add_argument("-o", "--output", default="output.json")
    ap.add_argument("--provider", choices=["anthropic", "openai", "gemini", "groq", "together", "ollama"])
    ap.add_argument("--model")
    ap.add_argument("--max-pages", type=int, help="pages per domain including the homepage (default 6)")
    ap.add_argument("--concurrency", type=int, help="domains processed in parallel (default 2)")
    ap.add_argument("--headed", action="store_true", help="show the browser window (debugging)")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args()


async def execute(settings, llm, search, domains):
    results = None
    try:
        async with BrowserManager(settings) as browser:
            results = await Pipeline(settings, browser, llm, search).run(domains)
    except Exception:
        if results is not None:
            raise
        logging.exception("Chromium failed to start; retrying with plain HTTP fetches")
        results = await Pipeline(settings, HttpBrowser(), llm, search).run(domains)
    return results


async def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    domains = list(args.domains or [])
    if args.input:
        domains += [
            line.strip()
            for line in Path(args.input).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
    domains = domains or DEFAULT_TARGETS

    settings = load_settings(
        provider=args.provider,
        model=args.model,
        max_pages=args.max_pages,
        concurrency=args.concurrency,
        headless=False if args.headed else None,
    )
    llm = make_llm_client(settings)
    if settings.tavily_api_key:
        search = TavilySearch(settings.tavily_api_key)
        logging.info("Search backend: Tavily")
    else:
        search = DuckDuckGoSearch()
        logging.info("Search backend: DuckDuckGo")

    started = datetime.now(timezone.utc)
    results = await execute(settings, llm, search, domains)

    totals = {
        "llm_calls": sum(r.usage.llm_calls for r in results),
        "search_calls": sum(r.usage.search_calls for r in results),
        "input_tokens": sum(r.usage.input_tokens for r in results),
        "output_tokens": sum(r.usage.output_tokens for r in results),
        "estimated_cost_usd": (
            None
            if any(r.usage.estimated_cost_usd is None for r in results)
            else round(sum(r.usage.estimated_cost_usd for r in results), 6)
        ),
    }
    payload = {
        "run": {
            "started_at": started.isoformat(timespec="seconds"),
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "provider": settings.provider,
            "model": settings.model,
            "targets": domains,
            "totals": totals,
        },
        "results": [r.model_dump() for r in results],
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logging.info("Wrote %s  (%s)", out, ", ".join(f"{r.domain}={r.status}" for r in results))
    return 0 if any(r.status != "failed" for r in results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
