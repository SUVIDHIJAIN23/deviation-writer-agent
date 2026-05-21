"""
Configuration — Model registry, constants, and default settings.
"""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig

load_dotenv()

# =============================================================================
# Constants
# =============================================================================
REQUIRED_FIELDS = ["event_description", "event_details"]
MAX_PROBE_ROUND = 3
INPUT_SUFFICIENCY_CUTOFF_SCORE = 7


# =============================================================================
# Model Registry
# =============================================================================
class ModelRegistry:

    @staticmethod
    @lru_cache(maxsize=8)
    def _create_model(
        model: str = "gemini-3.1-flash-lite",
        model_provider: str = "google-genai",
        temperature: float = 0.3,
    ) -> BaseChatModel:
        return init_chat_model(
            model=model,
            model_provider=model_provider,
            temperature=temperature,
            timeout=600,
            max_tokens=25000,
        )

    @classmethod
    def get(
        cls, config: RunnableConfig | None = None, task: str = "default"
    ) -> BaseChatModel:
        if config is None:
            return cls._create_model()

        model_config = config.get("configurable", {}).get("models", {})
        task_config = model_config.get(task, model_config.get("default", {}))

        model = task_config.get("model", "gemini-3.1-flash-lite")
        provider = task_config.get("provider", "google-genai")
        temperature = task_config.get("temperature", 0.3)
        return cls._create_model(model, provider, temperature)


# =============================================================================
# Default Config
# =============================================================================
DEFAULT_CONFIG = {
    "configurable": {
        "thread_id": "deviation-001",
        "user_id": "investigator",
        "models": {
            "extraction": {
                "model": "gemini-3.1-flash-lite",
                "provider": "google-genai",
                "temperature": 0.2,
            },
            "drafting": {
                "model": "gemini-3.1-flash-lite",
                "provider": "google-genai",
                "temperature": 0.5,
            },
            "default": {
                "model": "gemini-3.1-flash-lite",
                "provider": "google-genai",
                "temperature": 0.3,
            },
        },
        "rag_top_k": 10,
    }
}
