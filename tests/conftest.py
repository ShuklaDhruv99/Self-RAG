import os
from pathlib import Path

from dotenv import dotenv_values

# Offline tests build a chat model object but never call it, so a placeholder key is enough.
# Only use it when .env has no real key, otherwise it would override the real one in integration tests.
if not dotenv_values(Path(__file__).resolve().parents[1] / ".env").get("GROQ_API_KEY"):
    os.environ.setdefault("GROQ_API_KEY", "test-key-not-used")
