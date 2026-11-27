"""Tests the LangGraph workflow without calling OpenAI or Tavily (everything is faked)."""
from types import SimpleNamespace

import pytest

from agent import nodes
from agent.graph import build_graph


class FakeLLM:
    """Pretends to be ChatOpenAI. Returns a fixed classification and fixed text."""

    def __init__(self, classification: nodes.Classification):
        self.classification = classification
        self.prompts: list = []

    def with_structured_output(self, schema, method=None):
        return SimpleNamespace(invoke=lambda messages: self.classification)

    def invoke(self, messages):
        self.prompts.append(messages)
        return SimpleNamespace(content="FAKE ANSWER")


def empty_squad_request(**overrides) -> nodes.SquadRequest:
    fields = dict(formation=None, budget=None, league=None, nation=None, club=None, priority_stat=None)
    fields.update(overrides)
    return nodes.SquadRequest(**fields)


@pytest.fixture
def fake_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    searches: list[str] = []

    def fake_search(query, topic="general", time_range=None, max_results=5):
        searches.append(query)
        return [{"title": f"About {query}", "url": f"https://example.com/{len(searches)}", "content": "info"}]

    monkeypatch.setattr(nodes, "tavily_search", fake_search)

    def install(intent, entities=(), squad_request=None):
        llm = FakeLLM(
            nodes.Classification(
                intent=intent,
                entities=list(entities),
                squad_request=squad_request or empty_squad_request(),
            )
        )
        monkeypatch.setattr(nodes, "get_llm", lambda: llm)
        return llm

    return SimpleNamespace(install=install, searches=searches)


@pytest.mark.parametrize(
    "intent,entities",
    [
        ("research", []),
        ("team_comparison", ["Arsenal", "Liverpool"]),
        ("player_analysis", ["Erling Haaland"]),
        ("match_analysis", ["Real Madrid", "Barcelona"]),
    ],
)
def test_search_intents_go_through_search_and_analyze(fake_env, intent, entities):
    fake_env.install(intent, entities)
    state = build_graph().invoke({"question": "test question"})
    assert state["intent"] == intent
    assert state["answer"] == "FAKE ANSWER"
    assert state["sources"]  # URLs from the fake search
    assert fake_env.searches


def test_team_comparison_searches_each_team(fake_env):
    fake_env.install("team_comparison", ["Arsenal", "Liverpool"])
    build_graph().invoke({"question": "Compare Arsenal and Liverpool"})
    assert any("Arsenal" in q for q in fake_env.searches)
    assert any("Liverpool" in q for q in fake_env.searches)


def test_squad_intent_skips_search(fake_env):
    fake_env.install("squad", squad_request=empty_squad_request(formation="4-4-2", budget=400_000))
    state = build_graph().invoke({"question": "Build me a 4-4-2 with 400k"})
    assert fake_env.searches == []
    assert state["squad_result"]["formation"] == "4-4-2"
    assert len(state["squad_result"]["picks"]) == 11
    assert "FAKE ANSWER" in state["answer"]


def test_off_topic_is_declined(fake_env):
    fake_env.install("off_topic")
    state = build_graph().invoke({"question": "What's the weather?"})
    assert fake_env.searches == []
    assert "football" in state["answer"].lower()


def test_route_by_intent():
    assert nodes.route_by_intent({"intent": "squad"}) == "recommend_squad"
    assert nodes.route_by_intent({"intent": "off_topic"}) == "polite_decline"
    assert nodes.route_by_intent({"intent": "match_analysis"}) == "search"
