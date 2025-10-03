from typing import Any

class QueryProcessor:
    def __init__(self, llm_provider: Any, vector_store_manager: Any):
        self.llm_provider = llm_provider
        self.vector_store_manager = vector_store_manager