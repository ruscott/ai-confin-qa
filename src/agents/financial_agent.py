from pathlib import Path
from typing import Any

import yaml  # type: ignore[import]
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider

from src.models.model_provider import ModelProviderEnum
from src.models.persona import PersonaStrEnum

BASE_PATH = Path(__file__).parent.parent.resolve()


class FinancialAgentBuilder:
    def __init__(self, system_prompt_persona: PersonaStrEnum):
        self.system_prompt_persona: PersonaStrEnum = system_prompt_persona
        yaml_data: dict[str, Any] = self._load_yaml(system_prompt_persona)

        self.model_settings: dict[str, Any] = yaml_data.get("model_settings", {})
        self.provider_settings: dict[str, str] = yaml_data.get("provider", {})
        self.model: str = yaml_data.get("model", "llama3:latest")
        self.system_prompt: str = yaml_data.get("system_prompt", "")

    def _load_yaml(self, system_prompt_persona: PersonaStrEnum) -> Any:
        file_path = BASE_PATH / "prompts" / f"{system_prompt_persona.value}.yaml"

        if not file_path.exists():
            raise FileNotFoundError(
                f"System prompt YAML not found for persona: {system_prompt_persona.value}. "
                f"Expected at: {file_path}"
            )

        with open(file_path, encoding="utf-8") as f:
            return yaml.safe_load(f)

    def build_agent(self) -> Agent:
        """Construct and return an Agent based on the loaded YAML configuration."""
        if self.provider_settings.get("model_provider") == ModelProviderEnum.OLLAMA:
            self.model = self.get_ollama_model()

        if self.model:
            return Agent(
                model=self.model,
                system_prompt=self.system_prompt,
            )

        raise ValueError(
            f"Unsupported provider: {self.provider_settings.get('model_provider')}"
        )

    def get_ollama_model(self) -> OpenAIChatModel:
        """Helper to create an OpenAIChatModel with OllamaProvider."""
        base_url = self.provider_settings.get("base_url", "")
        provider = OllamaProvider(base_url=base_url)
        return OpenAIChatModel(
            model_name=self.model,
            provider=provider,
            settings=self.model_settings,
        )
