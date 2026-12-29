"""A minimal LangGraph agent graph (a deterministic foundation).

Structure: plan -> act -> router -> (tool | respond). Each node returns a partial state update.
Conditional routing chooses between executing tools or responding based on question length.
"""

from __future__ import annotations

from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from langgraph_agent.llm import FakeLLM, LLMBase
from langgraph_agent.state import AgentState, Message
from langgraph_agent.tools import (
    TOOLS_REGISTRY,
    extract_tool_input,
    format_tools,
    register_tools,
    retrieve_relevant_facts,
    select_tools,
)


def plan(state: AgentState, llm: LLMBase) -> dict[str, list[str] | str]:
    """Generate a strategic plan for the question using the LLM."""
    tools_info = format_tools()
    prompt = f"{tools_info}\n\nPlan for: {state['question']}"
    plan_text = llm.generate(prompt)
    return {"steps": [*state["steps"], f"plan: {plan_text}"], "plan": plan_text}


def act(state: AgentState) -> dict[str, list[str]]:
    """Identify and select tools needed to answer the question, using plan for context."""
    selected = select_tools(state["question"])
    plan_note = f" (plan: {state['plan']})" if state["plan"] else ""
    tools_str = ", ".join(selected) if selected else "none"
    return {
        "steps": [*state["steps"], f"act: identified tools [{tools_str}]{plan_note}"],
        "selected_tools": selected,
    }


def should_plan(state: AgentState) -> Literal["plan", "respond"]:
    """Route complex questions to planning, simple ones directly to respond."""
    q_lower = state["question"].lower()
    keywords = {"length", "upper", "lower", "word", "sentence", "count"}
    has_keyword = any(kw in q_lower for kw in keywords)
    return "plan" if (has_keyword or len(state["question"]) > 10) else "respond"


def _should_use_tool(state: AgentState) -> Literal["execute_tool", "respond"]:
    """Route to tool execution if tools were selected, else to respond."""
    if state["selected_tools"]:
        return "execute_tool"
    return "respond"


def execute_tool(state: AgentState) -> dict[str, list[str] | dict[str, int]]:
    """Execute all selected tools, extract input from question, record outcomes."""
    tool_names = state["selected_tools"]
    new_steps = state["steps"].copy()
    new_tool_results = state["tool_results"].copy()
    new_tool_calls = state["tool_calls"].copy()

    for tool_name in tool_names:
        try:
            if tool_name not in TOOLS_REGISTRY:
                result = f"tool: {tool_name} not found"
            else:
                tool_def = TOOLS_REGISTRY[tool_name]
                tool_input = extract_tool_input(state["question"], tool_name)
                tool_output = tool_def.func(tool_input)
                result = f"tool: {tool_name} returned {tool_output}"
        except Exception as e:
            result = f"tool: {tool_name} error - {type(e).__name__}"
        new_steps.append(result)
        new_tool_results.append(result)
        new_tool_calls[tool_name] = new_tool_calls.get(tool_name, 0) + 1

    return {
        "steps": new_steps,
        "tool_results": new_tool_results,
        "tool_calls": new_tool_calls,
    }


def respond(state: AgentState, llm: LLMBase) -> dict[str, str | list[Message] | int | list[str]]:
    """Generate final answer from context, update history, record facts."""
    context = f"{format_tools()}\n\n"
    if state["history"]:
        context += "Conversation history:\n"
        for msg in state["history"]:
            context += f"{msg['role']}: {msg['content']}\n"
        context += "\n"
    relevant_facts = retrieve_relevant_facts(state["question"], state["facts"])
    if relevant_facts:
        context += "Relevant facts:\n"
        for fact in relevant_facts:
            context += f"- {fact}\n"
        context += "\n"
    context += f"Question: {state['question']}\n\nSteps taken:\n"
    for step in state["steps"]:
        context += f"- {step}\n"
    if state["tool_results"]:
        context += "\nTool results:\n"
        for result in state["tool_results"]:
            context += f"- {result}\n"
    answer = llm.generate(context)
    new_history = state["history"].copy()
    new_history.append({"role": "user", "content": state["question"]})
    new_history.append({"role": "assistant", "content": answer})
    new_facts = state["facts"].copy()
    if state["tool_results"]:
        new_facts.append(f"{state['question']}: {', '.join(state['tool_results'])}")
    return {
        "answer": answer,
        "history": new_history,
        "turn_count": state["turn_count"] + 1,
        "facts": new_facts,
    }


def create_initial_state(
    question: str,
    history: list[Message] | None = None,
    facts: list[str] | None = None,
) -> AgentState:
    """Create initial state for a new question (optionally with prior history and facts)."""
    return {
        "question": question,
        "steps": [],
        "answer": "",
        "tool_results": [],
        "history": history or [],
        "turn_count": len(history or []) // 2,
        "selected_tools": [],
        "facts": facts or [],
        "tool_calls": {},
        "plan": "",
    }


def build_graph(llm: LLMBase | None = None) -> Any:
    """Build and compile the agent graph, defaulting to FakeLLM for testing."""
    if llm is None:
        llm = FakeLLM()

    register_tools()

    def plan_node(state: AgentState) -> dict[str, list[str] | str]:
        return plan(state, llm)

    def respond_node(
        state: AgentState,
    ) -> dict[str, str | list[Message] | int | list[str]]:
        return respond(state, llm)

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan_node)
    graph.add_node("act", act)
    graph.add_node("execute_tool", execute_tool)
    graph.add_node("respond", respond_node)
    graph.add_conditional_edges(
        START,
        should_plan,
        {"plan": "plan", "respond": "respond"},
    )
    graph.add_edge("plan", "act")
    graph.add_conditional_edges(
        "act",
        _should_use_tool,
        {"execute_tool": "execute_tool", "respond": "respond"},
    )
    graph.add_edge("execute_tool", "respond")
    graph.add_edge("respond", END)
    return graph.compile()
