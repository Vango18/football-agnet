"""Wires the nodes together into a LangGraph StateGraph.

    START -> classify --+--> search -> analyze ------------> END
                        +--> recommend_squad -> explain_squad -> END
                        +--> polite_decline ---------------> END
"""
from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from agent import nodes
from agent.state import AgentState


def build_graph():
    builder = StateGraph(AgentState)

    # 1. Register the nodes
    builder.add_node("classify", nodes.classify)
    builder.add_node("search", nodes.search)
    builder.add_node("analyze", nodes.analyze)
    builder.add_node("recommend_squad", nodes.recommend_squad)
    builder.add_node("explain_squad", nodes.explain_squad)
    builder.add_node("polite_decline", nodes.polite_decline)

    # 2. Connect them with edges
    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        nodes.route_by_intent,
        ["search", "recommend_squad", "polite_decline"],
    )
    builder.add_edge("search", "analyze")
    builder.add_edge("analyze", END)
    builder.add_edge("recommend_squad", "explain_squad")
    builder.add_edge("explain_squad", END)
    builder.add_edge("polite_decline", END)

    # 3. Compile into a runnable graph
    return builder.compile()


@lru_cache(maxsize=1)
def get_graph():
    return build_graph()


def run_agent(question: str) -> dict:
    """Run the whole workflow for one question and return the final state."""
    return get_graph().invoke({"question": question})
