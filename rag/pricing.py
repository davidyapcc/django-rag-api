from decimal import Decimal

from django.conf import settings

from .types import Usage

_MTOK = Decimal(1_000_000)


def chat_cost(usage: Usage) -> Decimal:
    return (
        Decimal(usage.input_tokens) * Decimal(str(settings.CHAT_INPUT_PRICE_PER_MTOK))
        + Decimal(usage.output_tokens) * Decimal(str(settings.CHAT_OUTPUT_PRICE_PER_MTOK))
    ) / _MTOK


def embedding_cost(usage: Usage) -> Decimal:
    return Decimal(usage.input_tokens) * Decimal(str(settings.EMBEDDING_PRICE_PER_MTOK)) / _MTOK


def token_cost(usage: Usage, input_price_per_mtok: float, output_price_per_mtok: float) -> Decimal:
    """Cost of one model call at the given per-million-token prices."""
    return (
        Decimal(usage.input_tokens) * Decimal(str(input_price_per_mtok))
        + Decimal(usage.output_tokens) * Decimal(str(output_price_per_mtok))
    ) / _MTOK
