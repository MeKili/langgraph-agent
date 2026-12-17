"""Run the agent graph on a question from the command line."""

from __future__ import annotations

import argparse

from langgraph_agent.graph import build_graph, create_initial_state
from langgraph_agent.state import AgentState


def run(question: str) -> AgentState:
    """Execute the agent graph on a question and return the final state."""
    initial = create_initial_state(question)
    result: AgentState = build_graph().invoke(initial)
    return result


def format_state(state: AgentState) -> str:
    """Format the agent state as a readable report."""
    lines = [f"Question: {state['question']}\n"]
    if state["steps"]:
        lines.append("Steps:")
        for step in state["steps"]:
            lines.append(f"  - {step}")
        lines.append("")
    if state["selected_tools"]:
        lines.append(f"Tools: {', '.join(state['selected_tools'])}")
        lines.append("")
    if state["tool_results"]:
        lines.append("Results:")
        for result in state["tool_results"]:
            lines.append(f"  - {result}")
        lines.append("")
    lines.append(f"Answer: {state['answer']}")
    if state["facts"]:
        lines.append(f"\nLearned facts: {len(state['facts'])}")
    return "\n".join(lines)


def main() -> None:
    """Parse args, run the agent graph, print the answer."""
    parser = argparse.ArgumentParser(description="Run the LangGraph agent.")
    parser.add_argument("question", help="the question to handle")
    parser.add_argument("-v", "--verbose", action="store_true", help="show detailed report")
    args = parser.parse_args()
    result = run(args.question)
    if args.verbose:
        print(format_state(result))
    else:
        print(result["answer"])


if __name__ == "__main__":
    main()
