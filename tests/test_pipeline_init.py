import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from yasrl.config.models import AdvancedConfig, DatabaseConfig, EmbeddingModelConfig, LLMModelConfig
from yasrl.exceptions import ConfigurationError
from yasrl.pipeline import RAGPipeline


def _create_config(
    postgres_uri: str = "postgresql://user:pass@localhost:5432/db",
    chunk_size: int = 256,
) -> AdvancedConfig:
    llm_cfg = LLMModelConfig(provider="openai", model_name="gpt-4o-mini")
    embedding_cfg = EmbeddingModelConfig(
        provider="openai",
        model_name="text-embedding-3-small",
        chunk_size=chunk_size,
    )
    database_cfg = DatabaseConfig(postgres_uri=postgres_uri)
    return AdvancedConfig(
        llm=llm_cfg,
        embedding=embedding_cfg,
        database=database_cfg,
    )


@pytest.fixture
def pipeline_dependencies():
    config = _create_config()
    config_manager = MagicMock()
    config_manager.load_config.return_value = config

    llm_provider = MagicMock()
    llm_provider.get_llm.return_value = "llm"
    llm_factory = MagicMock()
    llm_factory.create_provider.return_value = llm_provider

    embedding_provider = MagicMock()
    embedding_provider.get_embedding_model.return_value = "embed"
    embedding_provider.chunk_size = config.embedding.chunk_size
    embedding_factory = MagicMock()
    embedding_factory.create_provider.return_value = embedding_provider

    vector_store_instance = MagicMock()
    vector_store_cls = MagicMock(return_value=vector_store_instance)

    text_processor_instance = MagicMock()
    text_processor_cls = MagicMock(return_value=text_processor_instance)

    query_processor_instance = MagicMock()
    query_processor_cls = MagicMock(return_value=query_processor_instance)

    deps = SimpleNamespace(
        config=config,
        config_manager=config_manager,
        llm_provider=llm_provider,
        llm_factory=llm_factory,
        embedding_provider=embedding_provider,
        embedding_factory=embedding_factory,
        vector_store_instance=vector_store_instance,
        vector_store_cls=vector_store_cls,
        text_processor_instance=text_processor_instance,
        text_processor_cls=text_processor_cls,
        query_processor_instance=query_processor_instance,
        query_processor_cls=query_processor_cls,
    )
    return deps


@pytest.mark.asyncio
async def test_successful_initialization(pipeline_dependencies, caplog):
    deps = pipeline_dependencies

    mp = pytest.MonkeyPatch()
    mp.setenv("POSTGRES_URI", deps.config.database.postgres_uri)
    mp.setenv("OPENAI_API_KEY", "test-key")
    mp.setenv("YASRL_LOG_LEVEL", "DEBUG")

    try:
        pipeline = RAGPipeline(
            llm="openai",
            embed_model="openai",
            config_manager=deps.config_manager,
            llm_factory=deps.llm_factory,
            embedding_factory=deps.embedding_factory,
            vector_store_cls=deps.vector_store_cls,
            text_processor_cls=deps.text_processor_cls,
            query_processor_cls=deps.query_processor_cls,
        )

        with caplog.at_level(logging.DEBUG, logger=pipeline.logger.name):
            await pipeline.initialize()
    finally:
        mp.undo()

    assert pipeline._is_initialized is True
    assert pipeline.llm_provider is deps.llm_provider
    assert pipeline.embedding_provider is deps.embedding_provider
    assert pipeline.vector_store_manager is deps.vector_store_instance
    assert pipeline.text_processor is deps.text_processor_instance
    assert pipeline.query_processor is deps.query_processor_instance

    deps.llm_factory.create_provider.assert_called_once_with("openai", deps.config_manager)
    deps.embedding_factory.create_provider.assert_called_once()
    embed_args, _ = deps.embedding_factory.create_provider.call_args
    assert embed_args[0] == "openai"
    provider_config = embed_args[1]
    assert provider_config.openai_embedding_model == deps.config.embedding.model_name
    deps.vector_store_cls.assert_called_once_with(
        postgres_uri=deps.config.database.postgres_uri,
        vector_dimensions=deps.config.database.vector_dimensions,
        table_prefix=deps.config.database.table_prefix,
    )
    assert deps.vector_store_instance.test_connection.call_count == 1
    deps.text_processor_cls.assert_called_once_with(
        chunk_size=deps.config.embedding.chunk_size,
        chunk_overlap=deps.config.chunk_overlap,
    )
    deps.query_processor_cls.assert_called_once_with(
        vector_store=deps.vector_store_instance,
        embedding_provider=deps.embedding_provider,
        llm_provider=deps.llm_provider,
    )

    assert "RAGPipeline initialization completed" in caplog.text
    assert pipeline.logger.level == logging.DEBUG

    # undo already handled by finally block


@pytest.mark.asyncio
async def test_missing_postgres_uri_raises_configuration_error(pipeline_dependencies):
    deps = pipeline_dependencies
    deps.config.database.postgres_uri = ""
    deps.config_manager.load_config.return_value = deps.config

    mp = pytest.MonkeyPatch()
    mp.setenv("OPENAI_API_KEY", "test-key")
    mp.setenv("POSTGRES_URI", "")

    try:
        pipeline = RAGPipeline(
            llm="openai",
            embed_model="openai",
            config_manager=deps.config_manager,
            llm_factory=deps.llm_factory,
            embedding_factory=deps.embedding_factory,
            vector_store_cls=deps.vector_store_cls,
            text_processor_cls=deps.text_processor_cls,
            query_processor_cls=deps.query_processor_cls,
        )

        with pytest.raises(ConfigurationError) as exc:
            await pipeline.initialize()

        assert "POSTGRES_URI" in str(exc.value)
        assert pipeline._is_initialized is False
    finally:
        mp.undo()


@pytest.mark.asyncio
async def test_llm_provider_initialization_failure_is_wrapped(pipeline_dependencies):
    deps = pipeline_dependencies
    deps.llm_factory.create_provider.side_effect = ConfigurationError("missing key")

    mp = pytest.MonkeyPatch()
    mp.setenv("OPENAI_API_KEY", "test-key")
    mp.setenv("POSTGRES_URI", deps.config.database.postgres_uri)

    try:
        pipeline = RAGPipeline(
            llm="openai",
            embed_model="openai",
            config_manager=deps.config_manager,
            llm_factory=deps.llm_factory,
            embedding_factory=deps.embedding_factory,
            vector_store_cls=deps.vector_store_cls,
            text_processor_cls=deps.text_processor_cls,
            query_processor_cls=deps.query_processor_cls,
        )

        with pytest.raises(ConfigurationError) as exc:
            await pipeline.initialize()

        assert "LLM provider" in str(exc.value)
        assert pipeline._is_initialized is False
        deps.vector_store_cls.assert_not_called()
    finally:
        mp.undo()


@pytest.mark.asyncio
async def test_cleanup_closes_vector_store(pipeline_dependencies):
    deps = pipeline_dependencies

    mp = pytest.MonkeyPatch()
    mp.setenv("OPENAI_API_KEY", "test-key")
    mp.setenv("POSTGRES_URI", deps.config.database.postgres_uri)

    try:
        pipeline = RAGPipeline(
            llm="openai",
            embed_model="openai",
            config_manager=deps.config_manager,
            llm_factory=deps.llm_factory,
            embedding_factory=deps.embedding_factory,
            vector_store_cls=deps.vector_store_cls,
            text_processor_cls=deps.text_processor_cls,
            query_processor_cls=deps.query_processor_cls,
        )

        await pipeline.initialize()
        await pipeline.cleanup()

        assert deps.vector_store_instance.close.call_count == 1
        assert pipeline._is_initialized is False
    finally:
        mp.undo()
