from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

# Load environment variables from .env file
load_dotenv()


class Settings(BaseSettings):
    # API Settings
    port: int = Field(default=8000, description="Port to run the API server on")
    host: str = Field(default="0.0.0.0", description="Host to run the API server on")
    log_level: str = Field(default="INFO", description="Logging level")

    # Model Configuration
    model_name: str = Field(
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0", description="Base model name or path"
    )
    adapter_path: str = Field(
        default="adapters/domain_adapter", description="Path to save/load LoRA adapters"
    )

    # Training Configuration
    train_data_path: str = Field(
        default="data/coding_dataset.json", description="Path to training data"
    )
    per_device_train_batch_size: int = Field(default=2)
    gradient_accumulation_steps: int = Field(default=4)
    learning_rate: float = Field(default=2e-4)
    max_steps: int = Field(default=100)



    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
