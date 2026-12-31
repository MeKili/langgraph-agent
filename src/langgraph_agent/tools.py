"""Pure tools for the agent (no network calls, deterministic)."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class ToolDef:
    """Immutable definition of a tool with name, description, callable, and metadata."""

    name: str
    description: str
    func: Callable[[str], int | str]
    input_type: str = "text"
    output_type: str = "text"
    tags: tuple[str, ...] = ()
    example_input: str = ""


TOOLS_REGISTRY: dict[str, ToolDef] = {}  # Global registry of available tools


def get_length(text: str) -> int:
    """Return character count of text."""
    return len(text)


def uppercase(text: str) -> str:
    """Return text in uppercase."""
    return text.upper()


def lowercase(text: str) -> str:
    """Return text in lowercase."""
    return text.lower()


def count_words(text: str) -> int:
    """Return number of space-separated words."""
    return len(text.split())


def count_sentences(text: str) -> int:
    """Return number of sentences (split on .!? punctuation)."""
    sentences = re.split(r"[.!?]+", text)
    return len([s.strip() for s in sentences if s.strip()])


def reverse_text(text: str) -> str:
    """Return text reversed."""
    return text[::-1]


def register_tools() -> None:
    """Populate TOOLS_REGISTRY with all available tools."""
    TOOLS_REGISTRY["get_length"] = ToolDef(
        name="get_length",
        description="Returns the character length of the input text",
        func=get_length,
        input_type="text",
        output_type="number",
        tags=("analysis", "text_metrics"),
        example_input="hello world",
    )
    TOOLS_REGISTRY["uppercase"] = ToolDef(
        name="uppercase",
        description="Converts the input text to uppercase",
        func=uppercase,
        input_type="text",
        output_type="text",
        tags=("transformation", "case_conversion"),
        example_input="hello",
    )
    TOOLS_REGISTRY["lowercase"] = ToolDef(
        name="lowercase",
        description="Converts the input text to lowercase",
        func=lowercase,
        input_type="text",
        output_type="text",
        tags=("transformation", "case_conversion"),
        example_input="HELLO",
    )
    TOOLS_REGISTRY["count_words"] = ToolDef(
        name="count_words",
        description="Counts the number of words in the input text",
        func=count_words,
        input_type="text",
        output_type="number",
        tags=("analysis", "text_metrics"),
        example_input="one two three",
    )
    TOOLS_REGISTRY["count_sentences"] = ToolDef(
        name="count_sentences",
        description="Counts the number of sentences in the input text",
        func=count_sentences,
        input_type="text",
        output_type="number",
        tags=("analysis", "text_metrics"),
        example_input="Hello. How are you?",
    )
    TOOLS_REGISTRY["reverse_text"] = ToolDef(
        name="reverse_text",
        description="Reverses the input text",
        func=reverse_text,
        input_type="text",
        output_type="text",
        tags=("transformation",),
        example_input="hello",
    )
    TOOLS_REGISTRY["search_tools"] = ToolDef(
        name="search_tools",
        description="Searches for available tools by keyword in name or description",
        func=search_tools,
        input_type="text",
        output_type="text",
        tags=("meta", "discovery"),
        example_input="text analysis",
    )


def get_available_tools() -> list[ToolDef]:
    """Return all registered ToolDef objects."""
    return list(TOOLS_REGISTRY.values())


def select_tools(question: str) -> list[str]:
    """Match tools to question keywords; default to count_words for long questions."""
    tools: list[str] = []
    lower_q = question.lower()

    if "length" in lower_q:
        tools.append("get_length")
    if "upper" in lower_q or "uppercase" in lower_q:
        tools.append("uppercase")
    if "lower" in lower_q or "lowercase" in lower_q:
        tools.append("lowercase")
    if "reverse" in lower_q:
        tools.append("reverse_text")
    if "sentence" in lower_q:
        tools.append("count_sentences")
    elif "word" in lower_q or "count" in lower_q:
        tools.append("count_words")

    if not tools and len(question) > 15:
        tools.append("count_words")

    return tools


def extract_tool_input(question: str, tool_name: str) -> str:
    """Extract quoted text from question; fallback to entire question."""
    if '"' in question:
        parts = question.split('"')
        if len(parts) >= 3:
            return parts[1]
    if "'" in question:
        parts = question.split("'")
        if len(parts) >= 3:
            return parts[1]
    return question


def format_tools() -> str:
    """Format registered tools as a string for LLM prompts."""
    if not TOOLS_REGISTRY:
        return "No tools available."
    lines = ["Available tools:"]
    for tool in TOOLS_REGISTRY.values():
        lines.append(f"- {tool.name}: {tool.description}")
    return "\n".join(lines)


def retrieve_relevant_facts(question: str, facts: list[str], max_results: int = 3) -> list[str]:
    """Find most relevant facts from memory based on question keywords."""
    if not facts:
        return []

    keywords = set(question.lower().split())
    scored_facts = []

    for fact in facts:
        fact_words = set(fact.lower().split())
        overlap = len(keywords & fact_words)
        if overlap > 0:
            scored_facts.append((fact, overlap))

    scored_facts.sort(key=lambda x: x[1], reverse=True)
    return [fact for fact, _ in scored_facts[:max_results]]


def get_tools_by_tag(tag: str) -> list[ToolDef]:
    """Return all tools with a specific tag."""
    return [tool for tool in TOOLS_REGISTRY.values() if tag in tool.tags]


def get_tools_by_output_type(output_type: str) -> list[ToolDef]:
    """Return all tools that produce a specific output type."""
    return [tool for tool in TOOLS_REGISTRY.values() if tool.output_type == output_type]


def validate_tool_result(tool_name: str, result: int | str) -> bool:
    """Check if tool result matches the tool's declared output type."""
    if tool_name not in TOOLS_REGISTRY:
        return False
    tool = TOOLS_REGISTRY[tool_name]
    if tool.output_type == "number":
        return isinstance(result, int)
    if tool.output_type == "text":
        return isinstance(result, str)
    return True


def search_tools(query: str) -> str:
    """Search available tools by keyword in name or description."""
    if not query.strip():
        return "No search query provided."
    if not TOOLS_REGISTRY:
        return "No tools available."

    query_lower = query.lower()
    matches = []

    for tool in TOOLS_REGISTRY.values():
        if query_lower in tool.name.lower() or query_lower in tool.description.lower():
            matches.append(f"{tool.name}: {tool.description}")

    if not matches:
        return f"No tools found matching '{query}'."
    return f"Found {len(matches)} tool(s):\n" + "\n".join(f"- {m}" for m in matches)


def get_tools_info(tool_names: list[str] | None = None) -> str:
    """Get detailed info about tools; all if tool_names is None."""
    if not TOOLS_REGISTRY:
        return "No tools available."

    tools_to_show = []
    if tool_names:
        for name in tool_names:
            if name in TOOLS_REGISTRY:
                tools_to_show.append(TOOLS_REGISTRY[name])
    else:
        tools_to_show = list(TOOLS_REGISTRY.values())

    if not tools_to_show:
        return "No tools found."

    lines = []
    for tool in tools_to_show:
        lines.append(f"Tool: {tool.name}")
        lines.append(f"  Description: {tool.description}")
        lines.append(f"  Input: {tool.input_type}")
        lines.append(f"  Output: {tool.output_type}")
        if tool.tags:
            lines.append(f"  Tags: {', '.join(tool.tags)}")
        lines.append(f"  Example: {tool.example_input}")

    return "\n".join(lines)
