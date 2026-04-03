# config.py

from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    data_path: str = "data/convfinqa_dataset.json"


settings = AppSettings()
