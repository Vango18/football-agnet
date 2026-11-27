"""Loads settings from the .env file.

Lesson 1: keep secrets (API keys) out of your code by putting them in a .env file.
"""
import os

from dotenv import load_dotenv

load_dotenv()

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
