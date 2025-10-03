"""Placeholder query processor used during pipeline initialization."""

from __future__ import annotations

from typing import Any


class QueryProcessor:
    """Lightweight query processor placeholder.

    The full retrieval and generation workflow will be implemented in a
    subsequent phase. For now the class simply stores references to the core
    pipeline components to enable dependency wiring tests.
    """

    def __init__(
        self,
        *,
        vector_store: Any,
        embedding_provider: Any,
        llm_provider: Any,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider
        self.llm_provider = llm_provider

