"""The nodes (steps) of the LangGraph workflow.

Every node is a plain Python function:  state in  ->  dict of updates out.
Lesson 3: nodes & edges.   Lesson 4: classifier + routing.
Lesson 5/6: search + analysis.   Lesson 7: squad nodes.
"""
from datetime import date
from functools import lru_cache
from typing import Literal, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

import config
from agent import squad
from agent.prompts import (
    CLASSIFIER_PROMPT,
    OFF_TOPIC_REPLY,
    REPORT_TEMPLATES,
    SQUAD_EXPLAIN_PROMPT,
    SYSTEM_ANALYST,
)
from agent.state import AgentState
from agent.tools import tavily_search

Intent = Literal["research", "team_comparison", "player_analysis", "match_analysis", "squad", "off_topic"]

MAX_QUERIES = 4
RESULTS_PER_QUERY = 4
MAX_SNIPPET_CHARS = 1500
DEFAULT_BUDGET = 500_000


# ---------------------------------------------------------------- LLM helper
@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    """Create the chat model once and reuse it."""
    config.require_keys("OPENAI_API_KEY")
    return ChatOpenAI(model=config.OPENAI_MODEL)


# ------------------------------------------------- structured output schemas
class SquadRequest(BaseModel):
    formation: Optional[str] = Field(description='e.g. "4-3-3"; null if not a squad request')
    budget: Optional[int] = Field(description="Total coin budget, e.g. 500000")
    league: Optional[str] = Field(description="League filter, e.g. Premier League")
    nation: Optional[str] = Field(description="Nationality filter, e.g. Brazil")
    club: Optional[str] = Field(description="Club filter, e.g. Arsenal")
    priority_stat: Optional[str] = Field(
        description="pace, shooting, passing, dribbling, defending or physical"
    )


class Classification(BaseModel):
    intent: Intent = Field(description="The type of football question")
    entities: list[str] = Field(description="Clubs, players, competitions or matches mentioned")
    squad_request: SquadRequest


# ===================================================================== NODES
def classify(state: AgentState) -> dict:
    """Ask the LLM what kind of question this is (structured output)."""
    llm = get_llm().with_structured_output(Classification, method="json_schema")
    result: Classification = llm.invoke(
        [SystemMessage(CLASSIFIER_PROMPT), HumanMessage(state["question"])]
    )
    return {
        "intent": result.intent,
        "entities": result.entities,
        "squad_request": result.squad_request.model_dump() if result.intent == "squad" else None,
    }


def route_by_intent(state: AgentState) -> Literal["search", "recommend_squad", "polite_decline"]:
    """Conditional edge: decide which node runs after `classify`."""
    intent = state.get("intent")
    if intent == "squad":
        return "recommend_squad"
    if intent == "off_topic":
        return "polite_decline"
    return "search"


def build_queries(intent: str, question: str, entities: list[str]) -> list[dict]:
    """Turn the question into a few focused Tavily searches.

    Returns a list of {"query", "topic", "time_range"} dicts.
    """
    today = date.today()
    year = today.year
    # European seasons start in August: in Nov 2026 the season is "2026/27".
    start = year if today.month >= 7 else year - 1
    season = f"{start}/{(start + 1) % 100:02d}"
    news = {"topic": "news", "time_range": "month"}
    general = {"topic": "general", "time_range": None}
    queries: list[dict] = []

    if intent == "team_comparison":
        for team in entities[:3]:
            queries.append({"query": f"{team} football recent form results key players {year}", **news})
        queries.append({"query": f"{' vs '.join(entities[:2])} comparison {year}", **general})
    elif intent == "player_analysis":
        for player in entities[:2]:
            queries.append({"query": f"{player} footballer {year} season stats goals assists", **general})
            queries.append({"query": f"{player} latest news form", **news})
    elif intent == "match_analysis":
        fixture = " vs ".join(entities[:2]) if entities else question
        queries.append({"query": f"{fixture} next match date preview team news", **news})
        queries.append({"query": f"{fixture} {season} fixture result", **general})
        for team in entities[:2]:
            queries.append({"query": f"{team} recent results form", **news})
    else:  # research
        queries.append({"query": f"{question} {season} season", **general})
        queries.append({"query": question, **news})

    return queries[:MAX_QUERIES]


def search(state: AgentState) -> dict:
    """Run the Tavily searches and collect unique results."""
    config.require_keys("TAVILY_API_KEY")
    queries = build_queries(state["intent"], state["question"], state.get("entities") or [])

    results: list[dict] = []
    seen_urls: set[str] = set()
    for q in queries:
        for r in tavily_search(
            q["query"], topic=q["topic"], time_range=q["time_range"], max_results=RESULTS_PER_QUERY
        ):
            if r["url"] and r["url"] not in seen_urls:
                seen_urls.add(r["url"])
                results.append(r)
    return {"search_results": results}


def format_sources(results: list[dict]) -> str:
    """Number the search results so the LLM can cite them as [1], [2], ..."""
    return "\n\n".join(
        f"[{i}] {r['title']} ({r['url']})\n{r['content'][:MAX_SNIPPET_CHARS]}"
        for i, r in enumerate(results, start=1)
    )


def analyze(state: AgentState) -> dict:
    """Write the final report from the search results using the intent's template."""
    results = state.get("search_results") or []
    if not results:
        return {
            "answer": "Sorry, I couldn't find any up-to-date information for that. "
            "Try rephrasing or using full club/player names.",
            "sources": [],
        }

    template = REPORT_TEMPLATES.get(state["intent"], REPORT_TEMPLATES["research"])
    prompt = (
        f"Today's date: {date.today().isoformat()}\n"
        f"Question: {state['question']}\n"
        f"Entities: {', '.join(state.get('entities') or []) or 'n/a'}\n\n"
        f"Sources:\n{format_sources(results)}\n\n"
        f"Instructions:\n{template}"
    )
    response = get_llm().invoke([SystemMessage(SYSTEM_ANALYST), HumanMessage(prompt)])
    return {"answer": response.content, "sources": [r["url"] for r in results]}


def recommend_squad(state: AgentState) -> dict:
    """Pick players from the sample CSV with pandas."""
    req = state.get("squad_request") or {}
    formation = req.get("formation") or "4-3-3"
    if formation not in squad.FORMATIONS:
        formation = "4-3-3"
    result = squad.recommend(
        formation=formation,
        budget=req.get("budget") or DEFAULT_BUDGET,
        league=req.get("league"),
        nation=req.get("nation"),
        club=req.get("club"),
        priority_stat=req.get("priority_stat"),
    )
    return {"squad_result": result}


def explain_squad(state: AgentState) -> dict:
    """Let the LLM explain why the picked players fit."""
    result = state["squad_result"]
    table = squad.squad_to_markdown(result)

    if not result["picks"]:
        return {
            "answer": "I couldn't build a squad with those filters and budget. "
            "Try a bigger budget or fewer filters.",
            "sources": [],
        }

    filters = ", ".join(f"{k}={v}" for k, v in result["filters"].items() if v) or "none"
    prompt = SQUAD_EXPLAIN_PROMPT.format(
        question=state["question"],
        formation=result["formation"],
        budget=result["budget"],
        filters=filters,
        squad_table=table,
        total_cost=result["total_cost"],
        avg_overall=result["avg_overall"],
        unfilled=", ".join(result["unfilled"]) or "none",
    )
    explanation = get_llm().invoke([HumanMessage(prompt)]).content

    summary = (
        f"### Recommended {result['formation']} squad\n\n{table}\n"
        f"**Total cost:** {result['total_cost']:,} / {result['budget']:,} coins · "
        f"**Avg rating:** {result['avg_overall']}\n\n"
    )
    return {"answer": summary + explanation, "sources": []}


def polite_decline(state: AgentState) -> dict:
    return {"answer": OFF_TOPIC_REPLY, "sources": []}
