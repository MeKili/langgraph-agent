"""The state threaded through the agent graph."""

from __future__ import annotations

from typing import TypedDict


class Message(TypedDict):
    """Single message with role and content."""

    role: str
    content: str


class AgentState(TypedDict):
    """State threaded through agent graph.

    Fields: question (user input), steps (reasoning log), answer (final response),
    tool_results (tool outputs), history (conversation), turn_count (response count),
    selected_tools (identified tools), facts (learned information).
    """

    question: str
    steps: list[str]
    answer: str
    tool_results: list[str]
    history: list[Message]
    turn_count: int
    selected_tools: list[str]
    facts: list[str]
