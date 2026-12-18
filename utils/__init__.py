"""Utility package exports for RepoPilot. It exports OllamaClient, OllamaRequest, and build_log_message.

The logging helper formats messages for run output.
"""

from utils.logging import build_log_message
from utils.ollama_client import OllamaClient, OllamaRequest


__all__ = ["OllamaClient", "OllamaRequest", "build_log_message"]
