"""Terminal version of the assistant - handy before we build the Streamlit UI.

Run:  python cli.py
"""
from agent.graph import run_agent
from config import MissingKeyError


def main() -> None:
    print("Football Intelligence AI Assistant (type 'quit' to exit)\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"quit", "exit", "q"}:
            break
        if not question:
            continue
        try:
            state = run_agent(question)
        except MissingKeyError as e:
            print(f"\n[setup error] {e}\n")
            break
        except Exception as e:  # keep the loop alive on network/API errors
            print(f"\n[error] {e}\n")
            continue

        print(f"\n[intent: {state.get('intent')}]\n")
        print(state.get("answer", ""))
        if state.get("sources"):
            print("\nSources:")
            for i, url in enumerate(state["sources"], start=1):
                print(f"  [{i}] {url}")
        print()


if __name__ == "__main__":
    main()
