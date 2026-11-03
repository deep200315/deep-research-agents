"""The owner's Azure AI Foundry endpoints (OpenAI-compatible `/openai/v1`).

Read from `.env.azure`, which every project shares, so unknown keys are ignored. Keys stay
`SecretStr`; errors name variables, never values.
"""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.config import AzureModel


class AzureConfigError(ValueError):
    pass


class Endpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str
    api_key: SecretStr
    deployment: str


class AzureEndpoints(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", frozen=True)

    azure_deepseek_base_url: str | None = None
    azure_deepseek_api_key: SecretStr | None = None
    azure_deepseek_deployment: str | None = None
    azure_gpt4o_base_url: str | None = None
    azure_gpt4o_api_key: SecretStr | None = None
    azure_gpt4o_deployment: str | None = None
    azure_gpt6_base_url: str | None = None
    azure_gpt6_api_key: SecretStr | None = None
    azure_luna_deployment: str | None = None
    azure_sol_deployment: str | None = None

    @classmethod
    def load(cls, path: Path) -> "AzureEndpoints":
        if not path.is_file():
            raise AzureConfigError(f"Azure endpoints file not found: {path}")
        return cls(_env_file=path)

    def endpoint(self, model: AzureModel) -> Endpoint:
        prefix, deployment_var = {
            "deepseek-v4-pro": ("DEEPSEEK", "AZURE_DEEPSEEK_DEPLOYMENT"),
            "gpt-4o": ("GPT4O", "AZURE_GPT4O_DEPLOYMENT"),
            "gpt-6-luna": ("GPT6", "AZURE_LUNA_DEPLOYMENT"),
            "gpt-6.1-sol": ("GPT6", "AZURE_SOL_DEPLOYMENT"),
        }[model]
        values = {
            f"AZURE_{prefix}_BASE_URL": getattr(self, f"azure_{prefix.lower()}_base_url"),
            f"AZURE_{prefix}_API_KEY": getattr(self, f"azure_{prefix.lower()}_api_key"),
            deployment_var: getattr(self, deployment_var.lower()),
        }
        missing = [name for name, value in values.items() if not value]
        if missing:
            raise AzureConfigError(
                f"{model}: {', '.join(missing)} not set in the Azure endpoints file"
            )
        base_url, api_key, deployment = values.values()
        return Endpoint(base_url=base_url, api_key=api_key, deployment=deployment)
