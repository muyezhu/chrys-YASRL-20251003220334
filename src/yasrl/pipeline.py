from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Optional, Type

from yasrl.config.manager import ConfigurationManager
from yasrl.config.models import AdvancedConfig
from yasrl.exceptions import ConfigurationError
from yasrl.providers.embeddings import EmbeddingProviderFactory
from yasrl.providers.llm import LLMProviderFactory
from yasrl.query_processor import QueryProcessor
from yasrl.text_processor import TextProcessor
from yasrl.vector_store import VectorStoreManager


def _configure_logger(name: str) -> logging.Logger:
    """Configure and return a logger for the pipeline."""

    log_level_name = os.getenv("YASRL_LOG_LEVEL", "INFO").upper()
    log_level = getattr(logging, log_level_name, logging.INFO)

    logger = logging.getLogger(name)
    logger.setLevel(log_level)

    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=log_level,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )

    return logger


class RAGPipeline:
    """Main class orchestrating Retrieval-Augmented Generation components."""

    def __init__(
        self,
        llm: str,
        embed_model: str,
        *,
        config_manager: Optional[ConfigurationManager] = None,
        llm_factory: Optional[Type[LLMProviderFactory]] = None,
        embedding_factory: Optional[Type[EmbeddingProviderFactory]] = None,
        vector_store_cls: Optional[Type[VectorStoreManager]] = None,
        text_processor_cls: Optional[Type[TextProcessor]] = None,
        query_processor_cls: Optional[Type[QueryProcessor]] = None,
    ) -> None:
        """Initialize the pipeline with provider identifiers."""

        self.llm_name = llm
        self.embed_model_name = embed_model

        self.logger = _configure_logger(self.__class__.__name__)

        self.config_manager = config_manager or ConfigurationManager()
        self.llm_factory = llm_factory or LLMProviderFactory
        self.embedding_factory = embedding_factory or EmbeddingProviderFactory
        self.vector_store_cls = vector_store_cls or VectorStoreManager
        self.text_processor_cls = text_processor_cls or TextProcessor
        self.query_processor_cls = query_processor_cls or QueryProcessor

        self.config: Optional[AdvancedConfig] = None
        self.llm_provider: Any = None
        self.embedding_provider: Any = None
        self.vector_store_manager: Optional[VectorStoreManager] = None
        self.text_processor: Optional[TextProcessor] = None
        self.query_processor: Optional[QueryProcessor] = None

        self._is_initialized = False

    async def __aenter__(self) -> "RAGPipeline":
        await self.initialize()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.cleanup()

    async def initialize(self) -> None:
        """Asynchronously set up all pipeline components."""

        if self._is_initialized:
            self.logger.debug("RAGPipeline already initialized; skipping re-initialization.")
            return

        overall_start = perf_counter()
        self.logger.info("Initializing RAGPipeline components.")

        try:
            self.config = self._load_configuration()

            self.llm_provider = self._create_llm_provider()
            self._verify_llm_accessibility()

            self.embedding_provider = self._create_embedding_provider(self.config)
            self._verify_embedding_accessibility()

            self.vector_store_manager = self._create_vector_store(self.config)
            await self._test_database_connectivity()

            self.text_processor = self._create_text_processor(self.config)

            self.query_processor = self._create_query_processor()

            self._is_initialized = True
            elapsed = perf_counter() - overall_start
            self.logger.info("RAGPipeline initialization completed in %.2f seconds.", elapsed)

        except ConfigurationError:
            await self.cleanup()
            raise
        except Exception as exc:  # pragma: no cover - safeguard
            self.logger.exception("Unexpected error during pipeline initialization: %s", exc)
            await self.cleanup()
            raise

    async def cleanup(self) -> None:
        """Release all managed resources."""

        if self.vector_store_manager is not None:
            try:
                await asyncio.to_thread(self.vector_store_manager.close)
            except Exception as exc:  # pragma: no cover - defensive logging
                self.logger.warning("Failed to close vector store cleanly: %s", exc)

        self.vector_store_manager = None
        self.query_processor = None
        self.text_processor = None
        self.embedding_provider = None
        self.llm_provider = None
        self.config = None

        self._is_initialized = False

    @asynccontextmanager
    async def managed_pipeline(self) -> "RAGPipeline":
        """Async context manager wrapping initialization and cleanup."""

        await self.initialize()
        try:
            yield self
        finally:
            await self.cleanup()

    # Internal helpers -------------------------------------------------

    def _load_configuration(self) -> AdvancedConfig:
        start = perf_counter()
        try:
            config = self.config_manager.load_config()
        except ConfigurationError as exc:
            self.logger.error("Invalid configuration detected: %s", exc)
            raise ConfigurationError("Failed to load YASRL configuration. Please verify configuration files and environment variables.") from exc

        elapsed = perf_counter() - start
        self.logger.info("Configuration loaded in %.2f seconds.", elapsed)
        return config

    def _create_llm_provider(self):
        start = perf_counter()
        try:
            provider = self.llm_factory.create_provider(self.llm_name, self.config_manager)
        except ConfigurationError as exc:
            message = (
                f"Failed to initialize LLM provider '{self.llm_name}'. "
                "Ensure required environment variables are configured."
            )
            self.logger.error(message)
            raise ConfigurationError(message) from exc

        elapsed = perf_counter() - start
        self.logger.info("LLM provider '%s' initialized in %.2f seconds.", self.llm_name, elapsed)
        return provider

    def _verify_llm_accessibility(self) -> None:
        start = perf_counter()
        try:
            self.llm_provider.get_llm()
        except Exception as exc:
            message = (
                f"LLM provider '{self.llm_name}' is not accessible. "
                "Verify API credentials and network connectivity."
            )
            self.logger.error(message)
            raise ConfigurationError(message) from exc

        elapsed = perf_counter() - start
        self.logger.debug("LLM accessibility check completed in %.2f seconds.", elapsed)

    def _create_embedding_provider(self, config: AdvancedConfig):
        start = perf_counter()
        provider_config = self._build_embedding_config(config)
        try:
            provider = self.embedding_factory.create_provider(self.embed_model_name, provider_config)
        except ConfigurationError as exc:
            message = (
                f"Failed to initialize embedding provider '{self.embed_model_name}'. "
                "Ensure required environment variables are configured."
            )
            self.logger.error(message)
            raise ConfigurationError(message) from exc

        elapsed = perf_counter() - start
        self.logger.info(
            "Embedding provider '%s' initialized in %.2f seconds.",
            self.embed_model_name,
            elapsed,
        )
        return provider

    def _verify_embedding_accessibility(self) -> None:
        start = perf_counter()
        try:
            self.embedding_provider.get_embedding_model()
        except Exception as exc:
            message = (
                f"Embedding provider '{self.embed_model_name}' is not accessible. "
                "Verify model configuration and credentials."
            )
            self.logger.error(message)
            raise ConfigurationError(message) from exc

        elapsed = perf_counter() - start
        self.logger.debug("Embedding accessibility check completed in %.2f seconds.", elapsed)

    def _create_vector_store(self, config: AdvancedConfig) -> VectorStoreManager:
        if not config.database.postgres_uri:
            raise ConfigurationError(
                "POSTGRES_URI must be set to initialize the vector store."
            )

        start = perf_counter()
        manager = self.vector_store_cls(
            postgres_uri=config.database.postgres_uri,
            vector_dimensions=config.database.vector_dimensions,
            table_prefix=config.database.table_prefix,
        )
        elapsed = perf_counter() - start
        self.logger.info("Vector store manager initialized in %.2f seconds.", elapsed)
        return manager

    async def _test_database_connectivity(self) -> None:
        if self.vector_store_manager is None:
            return

        start = perf_counter()
        try:
            await asyncio.to_thread(self.vector_store_manager.test_connection)
        except Exception as exc:
            message = (
                "Unable to connect to the configured PostgreSQL instance. "
                "Verify that POSTGRES_URI is correct and the database is reachable."
            )
            self.logger.error(message)
            raise ConfigurationError(message) from exc

        elapsed = perf_counter() - start
        self.logger.info("Database connectivity verified in %.2f seconds.", elapsed)

    def _create_text_processor(self, config: AdvancedConfig) -> TextProcessor:
        chunk_size = config.embedding.chunk_size or getattr(
            self.embedding_provider, "chunk_size", 1024
        )
        start = perf_counter()
        processor = self.text_processor_cls(
            chunk_size=chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        elapsed = perf_counter() - start
        self.logger.info("Text processor initialized in %.2f seconds.", elapsed)
        return processor

    def _create_query_processor(self) -> QueryProcessor:
        start = perf_counter()
        processor = self.query_processor_cls(
            vector_store=self.vector_store_manager,
            embedding_provider=self.embedding_provider,
            llm_provider=self.llm_provider,
        )
        elapsed = perf_counter() - start
        self.logger.info("Query processor initialized in %.2f seconds.", elapsed)
        return processor

    def _build_embedding_config(self, config: AdvancedConfig) -> SimpleNamespace:
        provider = self.embed_model_name.lower()
        if provider == "openai":
            return SimpleNamespace(
                openai_api_key=os.getenv("OPENAI_API_KEY"),
                openai_embedding_model=config.embedding.model_name,
            )
        if provider == "gemini":
            return SimpleNamespace(
                google_api_key=os.getenv("GOOGLE_API_KEY"),
                gemini_embedding_model=config.embedding.model_name,
            )
        if provider == "opensource":
            return SimpleNamespace(
                opensource_embedding_model=config.embedding.model_name,
            )

        raise ConfigurationError(
            f"Unsupported embedding provider '{self.embed_model_name}'."
        )
