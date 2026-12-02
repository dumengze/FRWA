"""Local model integrations."""

from src.model_clients.ollama import OllamaClient, StructuredModelError, extract_json
from src.model_clients.openai_compatible import OpenAICompatibleClient

__all__ = ["OllamaClient", "OpenAICompatibleClient", "StructuredModelError", "extract_json"]
