"""LLM interface and implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod


class LLMBase(ABC):
    """Abstract base for pluggable LLM backends."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate response text from a prompt."""
        pass


class FakeLLM(LLMBase):
    """Deterministic LLM for testing; returns fixed response regardless of input."""

    def __init__(self, response: str = "This is a generated response.") -> None:
        """Initialize with a fixed response (for testing and offline use)."""
        self.response = response

    def generate(self, prompt: str) -> str:
        """Return the fixed response, ignoring input."""
        return self.response
