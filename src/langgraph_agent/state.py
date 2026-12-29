"""The state threaded through the agent graph."""

from __future__ import annotations

from typing import TypedDict


class Message(TypedDict):
    """Single message with role and content."""

    role: str
    content: str


class AgentState(TypedDict):
    """Agent state: question, steps, answer, results, history, tools, facts, turn count, plan."""

    question: str
    steps: list[str]
    answer: str
    tool_results: list[str]
    history: list[Message]
    turn_count: int
    selected_tools: list[str]
    facts: list[str]
    tool_calls: dict[str, int]
    plan: str
