import asyncio
import os
from unittest.mock import MagicMock, patch, AsyncMock

import pytest

from yasrl.exceptions import ConfigurationError
from yasrl.pipeline import RAGPipeline


@pytest.fixture
def mock_config_manager():
    with patch("yasrl.pipeline.ConfigurationManager") as mock:
        instance = mock.return_value
        instance.load_config.return_value = MagicMock(
            log_level="INFO",
            database=MagicMock(
                postgres_uri="postgresql://user:pass@host:5432/db",
                vector_dimensions=1536,
                table_prefix="test",
            ),
            embedding=MagicMock(chunk_size=512),
            chunk_overlap=100,
        )
        yield mock


@pytest.fixture
def mock_llm_provider_factory():
    with patch("yasrl.pipeline.LLMProviderFactory.create_provider") as mock:
        mock.return_value = MagicMock()
        yield mock


@pytest.fixture
def mock_embedding_provider_factory():
    with patch("yasrl.pipeline.EmbeddingProviderFactory.create_provider") as mock:
        mock.return_value = MagicMock()
        yield mock


@pytest.fixture
def mock_vector_store_manager():
    with patch("yasrl.pipeline.VectorStoreManager") as mock:
        instance = mock.return_value
        instance.vector_store = MagicMock()
        instance.vector_store.client = AsyncMock()
        instance.vector_store.client.connect = AsyncMock()
        instance.vector_store.client.close = AsyncMock()
        yield mock


@pytest.fixture
def mock_text_processor():
    with patch("yasrl.pipeline.TextProcessor") as mock:
        instance = mock.return_value
        yield mock


@pytest.fixture
def mock_query_processor():
    with patch("yasrl.pipeline.QueryProcessor") as mock:
        instance = mock.return_value
        yield mock


@pytest.mark.asyncio
async def test_successful_initialization(
    mock_config_manager,
    mock_llm_provider_factory,
    mock_embedding_provider_factory,
    mock_vector_store_manager,
    mock_text_processor,
    mock_query_processor,
):
    """
    Tests that RAGPipeline initializes successfully with valid configuration.
    """
    # Set environment variables to pass validation
    os.environ["OPENAI_API_KEY"] = "test_key"

    pipeline = await RAGPipeline.create(llm="openai", embed_model="openai")

    # Verify that components were initialized
    mock_config_manager.assert_called_once()
    mock_llm_provider_factory.assert_called_with("openai", mock_config_manager.return_value)
    mock_embedding_provider_factory.assert_called_with("openai", mock_config_manager.return_value.load_config.return_value)
    mock_vector_store_manager.assert_called_once()
    mock_text_processor.assert_called_once()
    mock_query_processor.assert_called_once()

    # Verify async init was called
    mock_vector_store_manager.return_value.vector_store.client.connect.assert_awaited_once()

    # Verify component wiring
    mock_query_processor.assert_called_with(
        llm_provider=mock_llm_provider_factory.return_value,
        vector_store_manager=mock_vector_store_manager.return_value,
    )

    await pipeline.close()
    mock_vector_store_manager.return_value.vector_store.client.close.assert_awaited_once()

    # Clean up environment variable
    del os.environ["OPENAI_API_KEY"]


@pytest.mark.asyncio
async def test_initialization_raises_configuration_error(
    mock_config_manager,
    mock_llm_provider_factory,
    mock_embedding_provider_factory,
):
    """
    Tests that RAGPipeline raises ConfigurationError for invalid setups.
    """
    # Unset environment variable to trigger error
    if "OPENAI_API_KEY" in os.environ:
        del os.environ["OPENAI_API_KEY"]

    # Make the factory raise the error
    mock_llm_provider_factory.side_effect = ConfigurationError("Missing API key")

    with pytest.raises(ConfigurationError, match="Missing API key"):
        await RAGPipeline.create(llm="openai", embed_model="openai")


@patch("yasrl.pipeline.logging")
@pytest.mark.asyncio
async def test_logging_configuration(
    mock_logging,
    mock_config_manager,
    mock_llm_provider_factory,
    mock_embedding_provider_factory,
    mock_vector_store_manager,
    mock_text_processor,
    mock_query_processor,
):
    """
    Tests that logging is configured correctly based on the config.
    """
    os.environ["OPENAI_API_KEY"] = "test_key"
    mock_config_manager.return_value.load_config.return_value.log_level = "DEBUG"

    await RAGPipeline.create(llm="openai", embed_model="openai")

    mock_logging.basicConfig.assert_called_with(level="DEBUG")
    
    # Check for a specific log message
    logger_instance = mock_logging.getLogger.return_value
    assert any("Logging level set to DEBUG" in call.args[0] for call in logger_instance.info.call_args_list)

    del os.environ["OPENAI_API_KEY"]