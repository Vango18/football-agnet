"""Streamlit web UI for the Football Intelligence AI Assistant.

Run:  streamlit run app.py
"""
import streamlit as st

from agent import squad
from agent.graph import run_agent
from agent.nodes import explain_squad
from config import MissingKeyError

INTENT_LABELS = {
    "research": "🔎 Football research",
    "team_comparison": "⚖️ Team comparison",
    "player_analysis": "👤 Player analysis",
    "match_analysis": "📊 Match analysis",
    "squad": "🎮 EA FC squad",
    "off_topic": "🚫 Off topic",
}

st.set_page_config(page_title="Football Intelligence AI", page_icon="⚽", layout="wide")
st.title("⚽ Football Intelligence AI Assistant")
st.caption("Research clubs and players, compare teams, analyse matches, and build EA Sports FC squads.")

if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role", "content", "intent", "sources"}


def show_message(msg: dict) -> None:
    with st.chat_message(msg["role"]):
        if msg.get("intent"):
            st.caption(INTENT_LABELS.get(msg["intent"], msg["intent"]))
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"Sources ({len(msg['sources'])})"):
                for i, url in enumerate(msg["sources"], start=1):
                    st.markdown(f"[{i}] {url}")


# ------------------------------------------------------------ Sidebar: squad builder
with st.sidebar:
    st.header("🎮 Squad Builder")
    st.caption("Uses a small hand-made sample dataset, not live EA data.")
    players = squad.load_players()
    with st.form("squad_form"):
        formation = st.selectbox("Formation", list(squad.FORMATIONS))
        budget = st.slider("Budget (coins)", 50_000, 3_000_000, 500_000, step=50_000, format="%d")
        league = st.selectbox("League", ["Any"] + sorted(players["league"].unique()))
        nation = st.selectbox("Nation", ["Any"] + sorted(players["nation"].unique()))
        priority = st.selectbox("Favour stat", ["None"] + squad.STATS)
        submitted = st.form_submit_button("Build squad")

    if submitted:
        result = squad.recommend(
            formation=formation,
            budget=budget,
            league=None if league == "Any" else league,
            nation=None if nation == "Any" else nation,
            priority_stat=None if priority == "None" else priority,
        )
        question = f"Build a {formation} squad with a {budget:,} coin budget"
        try:
            with st.spinner("Explaining your squad..."):
                answer = explain_squad({"question": question, "squad_result": result})["answer"]
        except Exception as e:
            # Still show the squad table if the OpenAI call fails (missing key, wrong model, network...).
            answer = squad.squad_to_markdown(result) + f"\n\n_(No AI explanation: {e})_"
        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append({"role": "assistant", "content": answer, "intent": "squad"})

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ------------------------------------------------------------ Chat
for msg in st.session_state.messages:
    show_message(msg)

if question := st.chat_input("Ask about clubs, players, matches or EA FC squads..."):
    user_msg = {"role": "user", "content": question}
    st.session_state.messages.append(user_msg)
    show_message(user_msg)

    with st.spinner("Thinking..."):
        try:
            state = run_agent(question)
            reply = {
                "role": "assistant",
                "content": state.get("answer", ""),
                "intent": state.get("intent"),
                "sources": state.get("sources", []),
            }
        except MissingKeyError as e:
            st.error(str(e))
            st.stop()
        except Exception as e:
            reply = {"role": "assistant", "content": f"Something went wrong: `{e}`"}

    st.session_state.messages.append(reply)
    show_message(reply)
