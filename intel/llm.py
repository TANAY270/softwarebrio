"""Step 3a: provider-agnostic structured output via *forced tool calling* + Pydantic validation."""
from __future__ import annotations

import copy
import json
import logging
from typing import Protocol, Type, TypeVar

from pydantic import BaseModel

from .config import Settings
from .cost import CostTracker, TokenUsage

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class ExtractionError(RuntimeError):
    pass


class LLMClient(Protocol):
    async def call_tool(
        self, *, system: str, user: str, tool_name: str, tool_description: str, schema: dict
    ) -> tuple[dict, TokenUsage]: ...


class AnthropicClient:
    def __init__(self, settings: Settings):
        from anthropic import AsyncAnthropic

        self.model = settings.model
        self.client = AsyncAnthropic(api_key=settings.api_key, max_retries=3)

    async def call_tool(self, *, system, user, tool_name, tool_description, schema):
        resp = await self.client.messages.create(
            model=self.model,
            max_tokens=2000,
            temperature=0,
            system=system,
            messages=[{"role": "user", "content": user}],
            tools=[{"name": tool_name, "description": tool_description, "input_schema": schema}],
            tool_choice={"type": "tool", "name": tool_name},  # model MUST answer in the schema
        )
        block = next((b for b in resp.content if b.type == "tool_use"), None)
        if block is None:
            raise ValueError("model returned no tool_use block")
        return dict(block.input), TokenUsage(resp.usage.input_tokens, resp.usage.output_tokens)


class OpenAICompatClient:
    """OpenAI, Groq, Together, Ollama (any OpenAI-compatible endpoint)."""

    def __init__(self, settings: Settings):
        from openai import AsyncOpenAI

        self.model = settings.model
        self.client = AsyncOpenAI(api_key=settings.api_key, base_url=settings.base_url, max_retries=3)

    async def call_tool(self, *, system, user, tool_name, tool_description, schema):
        resp = await self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            tools=[{"type": "function", "function": {"name": tool_name, "description": tool_description, "parameters": schema}}],
            tool_choice={"type": "function", "function": {"name": tool_name}},
        )
        calls = resp.choices[0].message.tool_calls
        if not calls:
            raise ValueError("model returned no tool call")
        raw_args = calls[0].function.arguments
        if not raw_args:
            raise ValueError("model returned empty tool arguments")
        parsed = raw_args if isinstance(raw_args, dict) else json.loads(raw_args)
        u = resp.usage
        return parsed, TokenUsage(
            getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0
        )


def inline_json_schema(schema: dict) -> dict:
    """Resolve local ``$ref`` / ``$defs`` so providers that reject ``$ref`` still get a tool schema."""
    schema = copy.deepcopy(schema)
    defs = schema.pop("$defs", {}) or {}
    defs.update(schema.pop("definitions", {}) or {})
    schema.pop("$schema", None)

    def walk(node, stack: frozenset[str]):
        if isinstance(node, list):
            return [walk(item, stack) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            name = str(node["$ref"]).rsplit("/", 1)[-1]
            extra = {k: walk(v, stack) for k, v in node.items() if k != "$ref"}
            if name in stack or name not in defs:
                return extra or {"type": "object"}
            resolved = walk(copy.deepcopy(defs[name]), stack | {name})
            if isinstance(resolved, dict):
                resolved.update(extra)
                return resolved
            return extra or resolved
        return {k: walk(v, stack) for k, v in node.items()}

    return walk(schema, frozenset())


def make_llm_client(settings: Settings) -> LLMClient:
    if not settings.api_key:
        raise RuntimeError(f"Missing API key for provider '{settings.provider}'. Copy .env.example to .env and fill it in.")
    return AnthropicClient(settings) if settings.provider == "anthropic" else OpenAICompatClient(settings)


async def structured_call(
    client: LLMClient, model_cls: Type[T], *, system: str, user: str, tool_name: str,
    tool_description: str, tracker: CostTracker, max_attempts: int = 2,
) -> T:
    """Call the LLM and validate against `model_cls`; on a schema violation, retry once with the error."""
    schema = inline_json_schema(model_cls.model_json_schema())
    prompt, last_err = user, None
    for _ in range(max_attempts):
        try:
            raw, usage = await client.call_tool(
                system=system, user=prompt, tool_name=tool_name, tool_description=tool_description, schema=schema
            )
            tracker.add_llm(usage)
            return model_cls.model_validate(raw)
        except ValueError as e:  # pydantic.ValidationError and JSONDecodeError both subclass ValueError
            last_err = e
            log.warning("structured output invalid (%s); retrying", str(e)[:200])
            prompt = f"{user}\n\nYour previous output was invalid:\n{str(e)[:800]}\nReturn a corrected output."
    raise ExtractionError(f"LLM output failed validation after {max_attempts} attempts: {last_err}")
