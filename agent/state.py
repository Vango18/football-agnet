"""The shared state that flows through every node of the LangGraph graph.

Lesson 3: each node receives the current state and returns a dict with the
keys it wants to update. LangGraph merges those updates into the state.
"""
from typing import Optional, TypedDict


class AgentState(TypedDict, total=False):
    question: str                 # what the user asked
    intent: str                   # research | team_comparison | player_analysis | match_analysis | squad | off_topic
    entities: list[str]           # teams / players / competitions mentioned
    squad_request: Optional[dict]  # formation, budget, filters (only for squad intent)
    search_results: list[dict]    # [{title, url, content}] from Tavily
    squad_result: Optional[dict]  # output of agent.squad.recommend
    answer: str                   # final markdown answer
    sources: list[str]            # URLs used in the answer
