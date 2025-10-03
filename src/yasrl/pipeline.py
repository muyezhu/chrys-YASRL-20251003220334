import logging
import time
from typing import Optional

from yasrl.config import ConfigurationManager
from yasrl.exceptions import ConfigurationError
from yasrl.providers.embeddings import EmbeddingProviderFactory
from yasrl.providers.llm import LLMProviderFactory
from yasrl.query_processor import QueryProcessor
from yasrl.text_processor import TextProcessor
from yasrl.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(self, llm: str, embed_model: str):
        """
        Initializes the RAGPipeline.

        Args:
            llm: The name of the LLM provider (e.g., "openai").
            embed_model: The name of the embedding provider (e.g., "openai").
        """
        start_time = time.time()
        self.config_manager = ConfigurationManager()
        self.config = self.config_manager.load_config()

        # Set up logging
        log_level = self.config.log_level.upper()
        logging.basicConfig(level=log_level)
        logger.info(f"Logging level set to {log_level}")

        # Validate environment variables for providers
        self._validate_provider_env_vars(llm, embed_model)

        # Initialize providers
        self.llm_provider = LLMProviderFactory.create_provider(llm, self.config_manager)
        self.embedding_provider = EmbeddingProviderFactory.create_provider(
            embed_model, self.config
        )
        logger.info(f"Initialized LLM provider: {llm}")
        logger.info(f"Initialized embedding provider: {embed_model}")

        # Initialize vector store
        self.vector_store_manager = VectorStoreManager(
            postgres_uri=self.config.database.postgres_uri,
            vector_dimensions=self.config.database.vector_dimensions,
            table_prefix=self.config.database.table_prefix,
        )
        logger.info("Initialized VectorStoreManager")

        # Initialize text processor
        chunk_size = TextProcessor.optimize_chunk_size(
            embed_model, self.config.embedding.chunk_size
        )
        self.text_processor = TextProcessor(
            chunk_size=chunk_size, chunk_overlap=self.config.chunk_overlap
        )
        logger.info(f"Initialized TextProcessor with chunk size: {chunk_size}")

        # Initialize query processor
        self.query_processor = QueryProcessor(
            llm_provider=self.llm_provider,
            vector_store_manager=self.vector_store_manager,
        )
        logger.info("Initialized QueryProcessor")

        end_time = time.time()
        logger.info(f"RAGPipeline initialization completed in {end_time - start_time:.2f} seconds")

    def _validate_provider_env_vars(self, llm: str, embed_model: str):
        """
        Validates that the required environment variables for the chosen providers exist.
        """
        try:
            # This will raise ConfigurationError if env vars are missing
            LLMProviderFactory.create_provider(llm, self.config_manager)
            EmbeddingProviderFactory.create_provider(embed_model, self.config)
        except ConfigurationError as e:
            logger.error(f"Configuration error: {e}")
            raise

    async def _async_init(self):
        """
        Asynchronously initializes components that require it, like database connections.
        """
        try:
            await self.vector_store_manager.vector_store.client.connect()
            logger.info("Database connection successful.")
        except Exception as e:
            logger.error(f"Failed to connect to the database: {e}")
            raise ConfigurationError(f"Failed to connect to the database: {e}") from e

    @classmethod
    async def create(cls, llm: str, embed_model: str) -> "RAGPipeline":
        """
        Factory method to create and asynchronously initialize the RAGPipeline.
        """
        pipeline = cls(llm, embed_model)
        await pipeline._async_init()
        return pipeline

    async def close(self):
        """
        Closes any open connections and cleans up resources.
        """
        if self.vector_store_manager and self.vector_store_manager.vector_store.client:
             await self.vector_store_manager.vector_store.client.close()
             logger.info("Database connection closed.")