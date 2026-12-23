import os

import pytest
from dotenv import load_dotenv

load_dotenv()

requires_openai = pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY", "").strip(),
    reason="OPENAI_API_KEY not set (needed for LLM/embedding calls)",
)
