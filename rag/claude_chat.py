"""Claude as a chat provider: the answer fallback when LLM_PROVIDER fails (ADR 0011).

It answers and rewrites with the same prompts, fencing and schemas as OpenAI (`JsonChat`), through
Claude's structured outputs. It doesn't embed: stored vectors come from another model.
"""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any, cast

from django.conf import settings

from .agent_models import _UNUSABLE_STOPS, anthropic_client, billed_usage, claude_errors
from .pricing import token_cost
from .providers import JsonChat, ProviderError
from .tracing import llm_call, set_attributes
from .types import Usage

logger = logging.getLogger(__name__)


class ClaudeChat(JsonChat):
    name = "anthropic"

    def __init__(self) -> None:
        self.client = anthropic_client()
        self.model = settings.ANTHROPIC_MODEL
        self.effort = settings.ANTHROPIC_EFFORT

    def _cost(self, usage: Usage) -> Decimal:
        return token_cost(
            usage, settings.ANTHROPIC_INPUT_PRICE_PER_MTOK, settings.ANTHROPIC_OUTPUT_PRICE_PER_MTOK
        )

    def _structured_chat(self, system: str, user: str, name: str, schema: dict) -> tuple[dict, Usage, str]:
        with llm_call("chat", self.name, self.model) as span:
            with claude_errors():
                resp = self.client.messages.create(
                    model=self.model,
                    max_tokens=settings.AGENT_MAX_OUTPUT_TOKENS,  # thinking included
                    system=system,
                    messages=[{"role": "user", "content": user}],
                    output_config={
                        "effort": cast(Any, self.effort),
                        "format": {"type": "json_schema", "schema": schema},
                    },
                )
            usage = billed_usage(resp.usage)
            set_attributes(
                span,
                gen_ai__response__id=resp.id,
                gen_ai__response__model=resp.model,
                gen_ai__response__finish_reasons=[resp.stop_reason] if resp.stop_reason else None,
                gen_ai__usage__input_tokens=usage.input_tokens,
                gen_ai__usage__output_tokens=usage.output_tokens,
            )
        # Refused or cut off: billed but unusable. Never log the text, which can quote the input.
        unusable = _UNUSABLE_STOPS.get(resp.stop_reason or "")
        if unusable:
            logger.warning("%s chat failed error=%s", self.name, resp.stop_reason)
            raise ProviderError(unusable, transient=False)
        text = "".join(b.text for b in resp.content if b.type == "text")
        return self._load(text), usage, resp.model
