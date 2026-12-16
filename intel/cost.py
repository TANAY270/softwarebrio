"""Bonus: per-domain token + cost tracking."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .config import PRICING_PER_MTOK
from .schemas import UsageStats


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0


def resolve_prices(model: str, price_in: Optional[float], price_out: Optional[float]):
    if price_in is not None and price_out is not None:
        return price_in, price_out
    for key in sorted(PRICING_PER_MTOK, key=len, reverse=True):  # longest prefix wins
        if model.startswith(key):
            return PRICING_PER_MTOK[key]
    return None, None


class CostTracker:
    def __init__(self, model: str, price_in: Optional[float] = None, price_out: Optional[float] = None):
        self.price_in, self.price_out = resolve_prices(model, price_in, price_out)
        self.llm_calls = self.search_calls = self.input_tokens = self.output_tokens = 0

    def add_llm(self, u: TokenUsage) -> None:
        self.llm_calls += 1
        self.input_tokens += u.input_tokens
        self.output_tokens += u.output_tokens

    def add_search(self) -> None:
        self.search_calls += 1

    def snapshot(self) -> UsageStats:
        cost = None
        if self.price_in is not None and self.price_out is not None:
            cost = round((self.input_tokens * self.price_in + self.output_tokens * self.price_out) / 1e6, 6)
        return UsageStats(
            llm_calls=self.llm_calls, search_calls=self.search_calls,
            input_tokens=self.input_tokens, output_tokens=self.output_tokens, estimated_cost_usd=cost,
        )
