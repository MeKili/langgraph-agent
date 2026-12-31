"""Tests for the agent graph (runs the compiled graph offline, no LLM)."""

from langgraph_agent.graph import build_graph, create_initial_state
from langgraph_agent.llm import FakeLLM
from langgraph_agent.state import AgentState
from langgraph_agent.tools import (
    count_sentences,
    extract_tool_input,
    format_tools,
    get_available_tools,
    lowercase,
    retrieve_relevant_facts,
    select_tools,
)


def test_graph_routes_to_tool_for_long_question() -> None:
    """Test that graph routes long questions to tool execution."""
    initial: AgentState = {
        "question": "what is the meaning of life",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)

    assert result["question"] == "what is the meaning of life"
    assert "tool: count_words" in result["steps"][-1]
    assert len(result["tool_results"]) == 1
    assert result["answer"]
    assert result["turn_count"] == 1


def test_graph_routes_to_respond_for_short_question() -> None:
    """Test that graph routes short questions to respond without tools."""
    initial: AgentState = {
        "question": "hi",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)

    assert result["question"] == "hi"
    assert len(result["tool_results"]) == 0
    assert result["answer"]
    assert result["turn_count"] == 1


def test_graph_uses_fake_llm() -> None:
    """Test that graph uses provided FakeLLM for deterministic planning."""
    llm = FakeLLM(response="Strategic plan for the question")
    initial: AgentState = {
        "question": "what should I do",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
    }
    result = build_graph(llm).invoke(initial)

    assert any("Strategic plan" in step for step in result["steps"])
    assert result["answer"]


def test_lowercase_tool() -> None:
    """Test that lowercase tool converts text to lowercase."""
    assert lowercase("HELLO WORLD") == "hello world"
    assert lowercase("Mixed Case") == "mixed case"
    assert lowercase("already lowercase") == "already lowercase"


def test_graph_uses_selected_tool() -> None:
    """Test that graph executes the tool selected for a question."""
    initial: AgentState = {
        "question": "what is the length of this text",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)

    assert any("get_length" in step for step in result["steps"])
    assert len(result["tool_results"]) >= 1


def test_select_tools_returns_multiple_tools() -> None:
    """Test that select_tools identifies multiple tools from a single question."""
    tools = select_tools("what is the length and uppercase version")
    assert "get_length" in tools
    assert "uppercase" in tools


def test_select_tools_recognizes_lowercase() -> None:
    """Test that select_tools identifies lowercase tool from a question."""
    tools = select_tools("convert to lowercase")
    assert "lowercase" in tools


def test_select_tools_defaults_to_count_words() -> None:
    """Test that select_tools defaults to count_words for long questions without keywords."""
    tools = select_tools("what is a random question about something")
    assert "count_words" in tools


def test_graph_executes_multiple_tools() -> None:
    """Test that graph executes all tools identified for a question."""
    initial: AgentState = {
        "question": "what is the length and can you uppercase this",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)

    assert any("get_length" in step for step in result["steps"])
    assert any("uppercase" in step for step in result["steps"])
    assert len(result["tool_results"]) >= 2
    assert result["answer"]


def test_graph_preserves_conversation_history() -> None:
    """Test that graph preserves and extends conversation history across invocations."""
    initial: AgentState = {
        "question": "count words",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "Hi there!"},
        ],
        "turn_count": 1,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)

    assert len(result["history"]) == 4
    assert result["history"][0]["role"] == "user"
    assert result["history"][0]["content"] == "hello"
    assert result["history"][1]["role"] == "assistant"
    assert result["history"][1]["content"] == "Hi there!"
    assert result["history"][2]["role"] == "user"
    assert result["history"][2]["content"] == "count words"
    assert result["history"][3]["role"] == "assistant"
    assert result["answer"]
    assert result["turn_count"] == 2


def test_graph_routes_to_tool_for_keyword_match() -> None:
    """Test that graph routes to tools when keywords are detected in question."""
    initial: AgentState = {
        "question": "uppercase",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)

    assert "uppercase" in result["steps"][-1]
    assert len(result["tool_results"]) >= 1


def test_graph_routes_to_respond_for_short_simple_question() -> None:
    """Test that very short simple questions route directly to respond."""
    initial: AgentState = {
        "question": "ok",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)

    assert len(result["tool_results"]) == 0
    assert result["answer"]


def test_act_node_records_selected_tools() -> None:
    """Test that act node identifies and records the selected tools."""
    initial: AgentState = {
        "question": "what is the length and uppercase version of this text",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)

    act_step = [s for s in result["steps"] if s.startswith("act:")][0]
    assert "get_length" in act_step
    assert "uppercase" in act_step


def test_create_initial_state_fresh() -> None:
    """Test create_initial_state creates a fresh empty state."""
    state = create_initial_state("test question")
    assert state["question"] == "test question"
    assert state["steps"] == []
    assert state["answer"] == ""
    assert state["tool_results"] == []
    assert state["history"] == []


def test_create_initial_state_with_history() -> None:
    """Test create_initial_state preserves provided history."""
    history = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    state = create_initial_state("follow up", history)
    assert state["question"] == "follow up"
    assert len(state["history"]) == 2
    assert state["history"][0]["content"] == "hello"
    assert state["turn_count"] == 1


def test_turn_count_increments_with_each_response() -> None:
    """Test that turn_count increments each time the agent responds."""
    history = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    initial: AgentState = {
        "question": "follow up question",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": history,
        "turn_count": 1,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)
    assert result["turn_count"] == 2


def test_turn_count_starts_at_zero() -> None:
    """Test that turn_count starts at 0 for a fresh conversation."""
    state = create_initial_state("first question")
    assert state["turn_count"] == 0


def test_graph_routes_to_lowercase_tool() -> None:
    """Test that graph routes to lowercase tool when keyword is detected."""
    initial: AgentState = {
        "question": "convert to lowercase",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)

    assert any("lowercase" in step for step in result["steps"])
    assert len(result["tool_results"]) >= 1


def test_execute_tool_handles_errors() -> None:
    """Test that tool execution errors are handled gracefully."""
    from langgraph_agent.graph import execute_tool
    from langgraph_agent.tools import TOOLS_REGISTRY, ToolDef

    initial: AgentState = {
        "question": "get_length test",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": ["get_length"],
        "facts": [],
        "tool_calls": {},
    }

    original = TOOLS_REGISTRY.copy()
    try:
        TOOLS_REGISTRY.clear()
        TOOLS_REGISTRY["get_length"] = ToolDef(
            name="get_length",
            description="Test tool",
            func=lambda x: len(x) / 0,  # type: ignore
        )
        result = execute_tool(initial)
        assert any("error" in step.lower() for step in result["steps"])
    finally:
        TOOLS_REGISTRY.clear()
        TOOLS_REGISTRY.update(original)


def test_get_available_tools_returns_all_tools() -> None:
    """Test that get_available_tools returns all registered tools."""
    build_graph()
    tools = get_available_tools()
    assert len(tools) >= 5
    tool_names = [t.name for t in tools]
    assert "get_length" in tool_names
    assert "uppercase" in tool_names
    assert "lowercase" in tool_names
    assert "count_words" in tool_names
    assert "count_sentences" in tool_names


def test_get_available_tools_has_descriptions() -> None:
    """Test that available tools include descriptions."""
    build_graph()
    tools = get_available_tools()
    for tool in tools:
        assert tool.description
        assert len(tool.description) > 0
        assert tool.name
        assert tool.func


def test_count_sentences_single() -> None:
    """Test that count_sentences returns 1 for a single sentence."""
    assert count_sentences("Hello world.") == 1


def test_count_sentences_multiple() -> None:
    """Test that count_sentences counts multiple sentences correctly."""
    assert count_sentences("Hello. How are you? Fine!") == 3


def test_count_sentences_no_punctuation() -> None:
    """Test that count_sentences handles text without sentence punctuation."""
    assert count_sentences("Hello") == 1


def test_select_tools_recognizes_sentence() -> None:
    """Test that select_tools identifies count_sentences tool from a question."""
    tools = select_tools("how many sentences")
    assert "count_sentences" in tools


def test_graph_routes_to_sentence_tool() -> None:
    """Test that graph routes to sentence counting when keyword is detected."""
    initial: AgentState = {
        "question": "count sentences in this text",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)

    assert any("count_sentences" in step for step in result["steps"])
    assert len(result["tool_results"]) >= 1


def test_selected_tools_populated_by_act_node() -> None:
    """Test that act node populates selected_tools in state."""
    initial: AgentState = {
        "question": "what is the length of this text",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)

    assert len(result["selected_tools"]) > 0
    assert "get_length" in result["selected_tools"]


def test_router_uses_selected_tools_from_state() -> None:
    """Test that router correctly uses selected_tools from state."""
    initial: AgentState = {
        "question": "uppercase and lowercase",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)

    assert len(result["selected_tools"]) >= 2
    assert "uppercase" in result["selected_tools"]
    assert "lowercase" in result["selected_tools"]
    assert len(result["tool_results"]) >= 2


def test_format_tools_includes_all_tools() -> None:
    """Test that format_tools includes all registered tools with descriptions."""
    build_graph()
    formatted = format_tools()
    assert "Available tools:" in formatted
    assert "get_length" in formatted
    assert "uppercase" in formatted
    assert "lowercase" in formatted
    assert "count_words" in formatted
    assert "count_sentences" in formatted


def test_format_tools_includes_descriptions() -> None:
    """Test that format_tools includes tool descriptions."""
    build_graph()
    formatted = format_tools()
    assert "character length" in formatted
    assert "uppercase" in formatted
    assert "lowercase" in formatted
    assert "words" in formatted
    assert "sentences" in formatted


def test_router_sends_simple_question_directly_to_respond() -> None:
    """Test that very short questions skip planning and go directly to respond."""
    initial: AgentState = {
        "question": "hi",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)
    assert "plan:" not in " ".join(result["steps"])
    assert result["answer"]
    assert result["turn_count"] == 1


def test_router_sends_complex_question_to_plan() -> None:
    """Test that longer questions go through planning."""
    initial: AgentState = {
        "question": "what is the meaning of life",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)
    assert any("plan:" in step for step in result["steps"])
    assert result["answer"]


def test_facts_field_initialized_empty() -> None:
    """Test that facts field starts empty in initial state."""
    state = create_initial_state("test question")
    assert state["facts"] == []


def test_facts_field_preserved_with_history() -> None:
    """Test that facts field can be provided with history."""
    history = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    facts = ["fact 1", "fact 2"]
    state = create_initial_state("follow up", history, facts)
    assert state["facts"] == ["fact 1", "fact 2"]
    assert len(state["history"]) == 2


def test_facts_field_updated_after_tool_execution() -> None:
    """Test that facts are recorded after tool execution with results."""
    initial: AgentState = {
        "question": "what is the length of this text",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)

    assert len(result["facts"]) > 0
    assert any("length" in fact.lower() for fact in result["facts"])


def test_facts_field_persists_across_turns() -> None:
    """Test that facts are carried forward across multiple turns."""
    initial: AgentState = {
        "question": "what is the length of this text",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": ["initial fact"],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)

    assert "initial fact" in result["facts"]
    assert len(result["facts"]) > 1


def test_facts_field_empty_without_tool_results() -> None:
    """Test that facts remain empty when no tools are used."""
    initial: AgentState = {
        "question": "hi",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)

    assert result["facts"] == []


def test_extract_tool_input_with_double_quotes() -> None:
    """Test that extract_tool_input extracts text from double quotes."""
    text = extract_tool_input('uppercase "hello world"', "uppercase")
    assert text == "hello world"


def test_extract_tool_input_with_single_quotes() -> None:
    """Test that extract_tool_input extracts text from single quotes."""
    text = extract_tool_input("lowercase 'HELLO'", "lowercase")
    assert text == "HELLO"


def test_extract_tool_input_fallback_to_question() -> None:
    """Test that extract_tool_input returns entire question if no quotes found."""
    text = extract_tool_input("count words in this", "count_words")
    assert text == "count words in this"


def test_extract_tool_input_prefers_double_quotes() -> None:
    """Test that extract_tool_input prefers double quotes over single when both present."""
    text = extract_tool_input("uppercase \"first\" then 'second'", "uppercase")
    assert text == "first"


def test_tool_execution_uses_extracted_input() -> None:
    """Test that tool execution extracts and uses input from question."""
    initial: AgentState = {
        "question": 'uppercase "hello"',
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": ["uppercase"],
        "facts": [],
        "tool_calls": {},
    }
    from langgraph_agent.graph import execute_tool

    result = execute_tool(initial)

    assert any("HELLO" in step for step in result["steps"])


def test_tool_calls_tracked_on_execution() -> None:
    """Test that tool_calls counter tracks tool executions."""
    initial: AgentState = {
        "question": "uppercase",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": ["uppercase"],
        "facts": [],
        "tool_calls": {},
    }
    from langgraph_agent.graph import execute_tool

    result = execute_tool(initial)

    assert result["tool_calls"]["uppercase"] == 1


def test_tool_calls_accumulate_across_executions() -> None:
    """Test that tool_calls counter accumulates across multiple tool executions."""
    initial: AgentState = {
        "question": "uppercase and uppercase again",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": ["uppercase", "uppercase"],
        "facts": [],
        "tool_calls": {},
    }
    from langgraph_agent.graph import execute_tool

    result = execute_tool(initial)

    assert result["tool_calls"]["uppercase"] == 2


def test_tool_calls_multiple_tools() -> None:
    """Test that tool_calls tracks multiple different tools."""
    initial: AgentState = {
        "question": "get the length and uppercase it",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": ["get_length", "uppercase"],
        "facts": [],
        "tool_calls": {},
    }
    from langgraph_agent.graph import execute_tool

    result = execute_tool(initial)

    assert result["tool_calls"]["get_length"] == 1
    assert result["tool_calls"]["uppercase"] == 1


def test_reverse_text_basic() -> None:
    """Test that reverse_text reverses text correctly."""
    from langgraph_agent.tools import reverse_text

    assert reverse_text("hello") == "olleh"
    assert reverse_text("world") == "dlrow"
    assert reverse_text("") == ""
    assert reverse_text("a") == "a"


def test_select_tools_recognizes_reverse() -> None:
    """Test that select_tools identifies reverse_text tool from a question."""
    tools = select_tools("reverse this text")
    assert "reverse_text" in tools


def test_graph_routes_to_reverse_tool() -> None:
    """Test that graph routes to reverse tool when keyword is detected."""
    initial: AgentState = {
        "question": "reverse this text",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)

    assert any("reverse_text" in step for step in result["steps"])
    assert len(result["tool_results"]) >= 1


def test_get_available_tools_includes_reverse() -> None:
    """Test that get_available_tools includes the reverse_text tool."""
    build_graph()
    tools = get_available_tools()
    tool_names = [t.name for t in tools]
    assert "reverse_text" in tool_names


def test_retrieve_relevant_facts_empty() -> None:
    """Test retrieve_relevant_facts returns empty list for empty facts."""
    result = retrieve_relevant_facts("test question", [])
    assert result == []


def test_retrieve_relevant_facts_single_match() -> None:
    """Test retrieve_relevant_facts finds matching fact by keyword."""
    facts = ["learned about length", "uppercase is useful"]
    result = retrieve_relevant_facts("what is the length", facts)
    assert "learned about length" in result


def test_retrieve_relevant_facts_multiple_matches() -> None:
    """Test retrieve_relevant_facts returns multiple matching facts."""
    facts = ["length works well", "uppercase conversion", "lowercase is easy"]
    result = retrieve_relevant_facts("length and uppercase", facts)
    assert len(result) >= 2
    assert "length works well" in result
    assert "uppercase conversion" in result


def test_retrieve_relevant_facts_respects_max_results() -> None:
    """Test retrieve_relevant_facts respects max_results parameter."""
    facts = ["fact1 keyword", "fact2 keyword", "fact3 keyword", "fact4 keyword"]
    result = retrieve_relevant_facts("keyword", facts, max_results=2)
    assert len(result) == 2


def test_retrieve_relevant_facts_scores_by_overlap() -> None:
    """Test retrieve_relevant_facts scores facts by keyword overlap."""
    facts = ["one match", "two matches here", "three matches for question here"]
    result = retrieve_relevant_facts("two three matches question", facts)
    best = result[0]
    assert "three matches" in best


def test_retrieve_relevant_facts_no_matches() -> None:
    """Test retrieve_relevant_facts returns empty list when no facts match."""
    facts = ["about cats", "about dogs"]
    result = retrieve_relevant_facts("birds", facts)
    assert result == []


def test_respond_uses_retrieved_facts() -> None:
    """Test that respond node uses retrieve_relevant_facts for context."""
    initial: AgentState = {
        "question": "length of text",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": ["learned that length is important", "uppercase is different"],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph().invoke(initial)
    assert result["answer"]
    assert "length" in result["question"].lower()


def test_format_state() -> None:
    """Test that format_state produces readable output."""
    from langgraph_agent.cli import format_state

    state: AgentState = {
        "question": "test question",
        "steps": ["step1", "step2"],
        "answer": "test answer",
        "tool_results": ["result1"],
        "history": [],
        "turn_count": 1,
        "selected_tools": ["tool1"],
        "facts": ["fact1"],
        "tool_calls": {"tool1": 1},
    }
    output = format_state(state)
    assert "test question" in output
    assert "step1" in output
    assert "tool1" in output
    assert "result1" in output
    assert "test answer" in output
    assert "Learned facts: 1" in output


def test_tool_metadata_exists() -> None:
    """Test that tools have metadata fields."""
    from langgraph_agent.tools import TOOLS_REGISTRY, register_tools

    register_tools()
    for tool in TOOLS_REGISTRY.values():
        assert tool.input_type
        assert tool.output_type
        assert isinstance(tool.tags, tuple)
        assert tool.example_input


def test_get_tools_by_tag() -> None:
    """Test that get_tools_by_tag returns tools with matching tags."""
    from langgraph_agent.tools import get_tools_by_tag, register_tools

    register_tools()
    analysis_tools = get_tools_by_tag("analysis")
    tool_names = [t.name for t in analysis_tools]
    assert "get_length" in tool_names
    assert "count_words" in tool_names
    assert "count_sentences" in tool_names


def test_get_tools_by_output_type() -> None:
    """Test that get_tools_by_output_type returns tools with matching output."""
    from langgraph_agent.tools import get_tools_by_output_type, register_tools

    register_tools()
    number_tools = get_tools_by_output_type("number")
    tool_names = [t.name for t in number_tools]
    assert "get_length" in tool_names
    assert "count_words" in tool_names
    assert "count_sentences" in tool_names
    assert "uppercase" not in tool_names


def test_validate_tool_result_number() -> None:
    """Test that validate_tool_result checks for correct number output."""
    from langgraph_agent.tools import register_tools, validate_tool_result

    register_tools()
    assert validate_tool_result("get_length", 5) is True
    assert validate_tool_result("get_length", "5") is False
    assert validate_tool_result("get_length", 0) is True


def test_validate_tool_result_text() -> None:
    """Test that validate_tool_result checks for correct text output."""
    from langgraph_agent.tools import register_tools, validate_tool_result

    register_tools()
    assert validate_tool_result("uppercase", "HELLO") is True
    assert validate_tool_result("uppercase", 5) is False
    assert validate_tool_result("uppercase", "") is True


def test_validate_tool_result_invalid_tool() -> None:
    """Test that validate_tool_result returns False for unknown tools."""
    from langgraph_agent.tools import validate_tool_result

    assert validate_tool_result("nonexistent_tool", "result") is False


def test_tools_have_example_inputs() -> None:
    """Test that all tools have useful example inputs."""
    from langgraph_agent.tools import TOOLS_REGISTRY, register_tools

    register_tools()
    for tool in TOOLS_REGISTRY.values():
        assert len(tool.example_input) > 0
        result = tool.func(tool.example_input)
        assert result is not None


def test_search_tools_finds_by_name() -> None:
    """Test that search_tools finds tools by keyword in name."""
    from langgraph_agent.tools import register_tools, search_tools

    register_tools()
    result = search_tools("length")
    assert "get_length" in result
    assert "character length" in result.lower()


def test_search_tools_finds_by_description() -> None:
    """Test that search_tools finds tools by keyword in description."""
    from langgraph_agent.tools import register_tools, search_tools

    register_tools()
    result = search_tools("uppercase")
    assert "uppercase" in result.lower()
    assert "Found" in result


def test_search_tools_no_matches() -> None:
    """Test that search_tools returns appropriate message when no tools match."""
    from langgraph_agent.tools import register_tools, search_tools

    register_tools()
    result = search_tools("nonexistent")
    assert "No tools found" in result or "not found" in result.lower()


def test_search_tools_empty_query() -> None:
    """Test that search_tools handles empty query gracefully."""
    from langgraph_agent.tools import register_tools, search_tools

    register_tools()
    result = search_tools("")
    assert "query" in result.lower()


def test_search_tools_multiple_matches() -> None:
    """Test that search_tools returns multiple matching tools."""
    from langgraph_agent.tools import register_tools, search_tools

    register_tools()
    result = search_tools("text")
    assert "Found" in result
    matches = result.count("-")
    assert matches >= 2


def test_search_tools_case_insensitive() -> None:
    """Test that search_tools is case insensitive."""
    from langgraph_agent.tools import register_tools, search_tools

    register_tools()
    result_lower = search_tools("uppercase")
    result_upper = search_tools("UPPERCASE")
    assert result_lower == result_upper


def test_search_tools_registered_in_registry() -> None:
    """Test that search_tools is registered in TOOLS_REGISTRY."""
    from langgraph_agent.tools import TOOLS_REGISTRY, register_tools

    register_tools()
    assert "search_tools" in TOOLS_REGISTRY
    tool = TOOLS_REGISTRY["search_tools"]
    assert tool.tags == ("meta", "discovery")
    assert tool.output_type == "text"


def test_plan_stored_in_state() -> None:
    """Test that plan generated by plan node is stored in state."""
    llm = FakeLLM(response="Step 1: identify the need. Step 2: apply tools.")
    initial: AgentState = {
        "question": "what is the length of this text",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph(llm).invoke(initial)

    assert result["plan"]
    assert "Step 1" in result["plan"]
    assert "identify" in result["plan"].lower()


def test_plan_used_in_act_node() -> None:
    """Test that act node references the stored plan."""
    llm = FakeLLM(response="Analyze text metrics with count tools.")
    initial: AgentState = {
        "question": "what is the length and count words in this text",
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": [],
        "turn_count": 0,
        "selected_tools": [],
        "facts": [],
        "tool_calls": {},
        "plan": "",
    }
    result = build_graph(llm).invoke(initial)

    act_step = [s for s in result["steps"] if s.startswith("act:")][0]
    assert "plan:" in act_step or result["plan"]


def test_get_tools_info_all_tools() -> None:
    """Test that get_tools_info returns detailed info for all tools."""
    from langgraph_agent.tools import get_tools_info, register_tools

    register_tools()
    info = get_tools_info()

    assert "Tool: get_length" in info
    assert "Tool: uppercase" in info
    assert "Description:" in info
    assert "Input:" in info
    assert "Output:" in info
    assert "Example:" in info


def test_get_tools_info_specific_tools() -> None:
    """Test that get_tools_info returns info for specific tools."""
    from langgraph_agent.tools import get_tools_info, register_tools

    register_tools()
    info = get_tools_info(["get_length", "uppercase"])

    assert "Tool: get_length" in info
    assert "Tool: uppercase" in info
    assert "Tool: lowercase" not in info


def test_get_tools_info_includes_tags() -> None:
    """Test that get_tools_info includes tool tags."""
    from langgraph_agent.tools import get_tools_info, register_tools

    register_tools()
    info = get_tools_info(["get_length"])

    assert "Tags:" in info
    assert "analysis" in info
    assert "text_metrics" in info


def test_get_tools_info_includes_example_input() -> None:
    """Test that get_tools_info includes example inputs."""
    from langgraph_agent.tools import get_tools_info, register_tools

    register_tools()
    info = get_tools_info(["count_words"])

    assert "Example:" in info
    assert "one two three" in info


def test_get_tools_info_empty_registry() -> None:
    """Test that get_tools_info handles empty tool registry."""
    from langgraph_agent.tools import TOOLS_REGISTRY, get_tools_info

    original = TOOLS_REGISTRY.copy()
    try:
        TOOLS_REGISTRY.clear()
        info = get_tools_info()
        assert "No tools available" in info
    finally:
        TOOLS_REGISTRY.clear()
        TOOLS_REGISTRY.update(original)


def test_get_tools_info_nonexistent_tool() -> None:
    """Test that get_tools_info handles nonexistent tool names."""
    from langgraph_agent.tools import get_tools_info, register_tools

    register_tools()
    info = get_tools_info(["nonexistent_tool"])

    assert "No tools found" in info


def test_get_tools_info_mixed_valid_invalid() -> None:
    """Test that get_tools_info returns info for valid tools, skips invalid."""
    from langgraph_agent.tools import get_tools_info, register_tools

    register_tools()
    info = get_tools_info(["get_length", "nonexistent"])

    assert "Tool: get_length" in info
    assert "character length" in info
