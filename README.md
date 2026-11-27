# ⚽ Football Intelligence AI Assistant

An AI agent that researches football clubs and players, compares teams, analyses matches and recommends EA Sports FC squads.
Built with **LangGraph** (workflow), **OpenAI** (reasoning and writing), **Tavily** (web search), **pandas** (player data) and **Streamlit** (UI).

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env               # then put your keys in .env
```

You need:
- an OpenAI API key: https://platform.openai.com/api-keys
- a Tavily API key (free tier available): https://app.tavily.com

## Run

```powershell
python cli.py            # chat in the terminal
streamlit run app.py     # web UI at http://localhost:8501
pytest                   # tests (offline, no API keys needed)
```

Try these questions:

| Question | Feature |
|---|---|
| Who is Arsenal's top scorer this season? | Football research |
| Compare Real Madrid and Barcelona | Team comparison |
| Analyse Erling Haaland vs Kylian Mbappé | Player analysis |
| Preview the next Manchester derby | Match analysis |
| Build me a 4-3-3 with a 500k budget, Premier League only | EA FC squad |

## How it works

```mermaid
graph TD
    START([start]) --> classify
    classify -. research / comparison / player / match .-> search
    classify -. squad .-> recommend_squad
    classify -. off topic .-> polite_decline
    search --> analyze --> END([end])
    recommend_squad --> explain_squad --> END
    polite_decline --> END
```

1. **classify**: the LLM reads the question and returns structured output: the intent, the entities (teams/players) and any squad settings.
2. **route_by_intent**: a *conditional edge* picks the next node.
3. **search**: builds 1–4 focused Tavily queries (news from the last month for form/matches, general web for profiles).
4. **analyze**: the LLM writes a report using a template for that intent and cites the sources as [1], [2] and so on.
5. **recommend_squad**: plain pandas code picks the best affordable XI from `data/fc_players.csv`.
6. **explain_squad**: the LLM explains why those players fit.

## Project structure

```
config.py            loads API keys from .env
agent/state.py       the shared AgentState
agent/prompts.py     all prompts and report templates
agent/tools.py       Tavily search wrapper
agent/squad.py       pandas squad recommender
agent/nodes.py       the graph nodes
agent/graph.py       builds the LangGraph workflow
data/fc_players.csv  sample EA FC player data
cli.py / app.py      terminal and Streamlit interfaces
tests/               offline tests (LLM and search are faked)
```

> **About the player data:** `data/fc_players.csv` is a small hand-prepared sample. Its ratings, stats, clubs and prices are approximate and are **not** official EA Sports FC data. Edit or extend it freely.

## Lesson plan (8 × 50 min)

| # | Topic | Files |
|---|---|---|
| 1 | What is an AI agent? Setup, venv, API keys, first OpenAI call | `config.py`, `.env` |
| 2 | Web search with Tavily, then summarising the results with OpenAI | `agent/tools.py` |
| 3 | LangGraph basics: state, nodes, edges. Build a 2-node graph search → analyze | `agent/state.py`, `agent/graph.py` |
| 4 | Structured output and conditional routing (the classifier) | `classify`, `route_by_intent` in `agent/nodes.py` |
| 5 | Team comparison and player analysis: prompt templates and query building | `agent/prompts.py`, `build_queries` |
| 6 | Match analysis, citations, handling missing information | `analyze`, `SYSTEM_ANALYST` |
| 7 | EA FC squad recommender with pandas, then an LLM explanation | `agent/squad.py`, `data/fc_players.csv` |
| 8 | Streamlit UI, testing with fakes, wrap-up | `app.py`, `tests/` |

## Ideas to extend

- Add memory (LangGraph checkpointer) so follow-up questions work ("and what about their defence?").
- Add more formations or players to the CSV.
- Restrict Tavily to trusted football sites with `include_domains`.
