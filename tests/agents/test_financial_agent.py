from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.agents.financial_agent import FinancialAgentBuilder
from src.models.persona import PersonaStrEnum

# --------------------------
# Fixtures / Mocks
# --------------------------


@pytest.fixture
def mock_yaml_data_single() -> dict[str, Any]:
    """Provide a consistent mock YAML configuration for testing."""
    return {
        "model_settings": {"temperature": 0.0},
        "provider": {"model_provider": "ollama", "base_url": "http://mock"},
        "model": "mock-model",
        "system_prompt": "SYSTEM PROMPT MOCK",
    }


@pytest.fixture
def mock_openai_chat_model() -> MagicMock:
    """Mock OpenAIChatModel to avoid real API calls during tests."""
    return MagicMock()


@pytest.fixture
def mock_agent() -> MagicMock:
    """Mock Agent to verify instantiation without executing real logic."""
    return MagicMock()


# --------------------------
# Tests
# --------------------------


@patch("src.agents.financial_agent.yaml.safe_load")
@patch("src.agents.financial_agent.OpenAIChatModel")
@patch("src.agents.financial_agent.OllamaProvider")
@patch("src.agents.financial_agent.Agent")
@pytest.mark.parametrize(
    "persona_enum",
    [PersonaStrEnum.ANALYST, PersonaStrEnum.CALCULATOR],
)
def test_build_agent(
    mock_agent_cls: MagicMock,
    mock_ollama_provider: MagicMock,
    mock_openai_model_cls: MagicMock,
    mock_yaml_load: MagicMock,
    mock_yaml_data_single: dict[str, Any],
    persona_enum: PersonaStrEnum,
) -> None:
    """
    Test FinancialAgentBuilder builds an Agent correctly for multiple personas.
    """
    # --------------------------
    # Arrange
    # --------------------------
    mock_yaml_load.return_value = mock_yaml_data_single
    mock_openai_model_cls.return_value = mock_openai_model_cls

    # --------------------------
    # Act
    # --------------------------
    builder = FinancialAgentBuilder(persona_enum)
    agent = builder.build_agent()

    # --------------------------
    # Assert
    # --------------------------
    mock_yaml_load.assert_called_once()  # YAML loaded
    if mock_yaml_data_single["provider"]["model_provider"] == "OLLAMA":
        mock_ollama_provider.assert_called_once_with(base_url="http://mock")
        mock_openai_model_cls.assert_called_once_with(
            model_name="mock-model",
            provider=mock_ollama_provider.return_value,
            settings=mock_yaml_data_single["model_settings"],
        )

    mock_agent_cls.assert_called_once_with(
        model=mock_openai_model_cls.return_value,
        system_prompt="SYSTEM PROMPT MOCK",
    )
    assert agent == mock_agent_cls.return_value


def test_load_yaml_file_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Ensure FileNotFoundError is raised if YAML file does not exist.
    """
    builder = FinancialAgentBuilder.__new__(FinancialAgentBuilder)
    builder.system_prompt_persona = PersonaStrEnum.ANALYST

    monkeypatch.setattr("src.agents.financial_agent.BASE_PATH", Path("/non/existent"))

    with pytest.raises(FileNotFoundError):
        builder._load_yaml(builder.system_prompt_persona)
