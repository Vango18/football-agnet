"""Loads settings from the .env file.

Lesson 1: keep secrets (API keys) out of your code by putting them in a .env file.
"""
import os

from dotenv import load_dotenv

load_dotenv()  # local development: read keys from .env


def _load_streamlit_secrets() -> None:
    """On Streamlit Community Cloud, keys live in st.secrets (TOML), not in .env.

    Copy them into environment variables so the rest of the code works the same everywhere.
    """
    try:
        import streamlit as st

        for name in ("OPENAI_API_KEY", "TAVILY_API_KEY", "OPENAI_MODEL"):
            if not os.getenv(name) and name in st.secrets:
                os.environ[name] = str(st.secrets[name])
    except Exception:
        pass  # no secrets.toml (e.g. running cli.py or tests locally)


_load_streamlit_secrets()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")


class MissingKeyError(RuntimeError):
    """Raised when an API key the agent needs is not set."""


def require_keys(*names: str) -> None:
    """Fail early with a friendly message if a key is missing."""
    missing = [n for n in names if not os.getenv(n)]
    if missing:
        raise MissingKeyError(
            f"Missing {', '.join(missing)}. Copy .env.example to .env and add your keys."
        )
