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


def main() -> None:
    """Parse args, run the agent graph, print the answer."""
    parser = argparse.ArgumentParser(description="Run the LangGraph agent.")
    parser.add_argument("question", help="the question to handle")
    args = parser.parse_args()
    print(run(args.question)["answer"])


if __name__ == "__main__":
    main()
