"""One place that knows how to reach your model in Microsoft Foundry.

Uses the Azure OpenAI v1 API: the standard OpenAI SDK pointed at your
Foundry resource. No api-version needed. Settings come from the .env file
at the repo root (copy .env.example to .env and fill it in).
"""

import os
from functools import lru_cache

from dotenv import find_dotenv, load_dotenv
from openai import AsyncOpenAI

load_dotenv(find_dotenv(usecwd=True))

CHAT_MODEL = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-5.4-mini")


@lru_cache
def get_client() -> AsyncOpenAI:
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
    key = os.getenv("AZURE_OPENAI_API_KEY", "")
    if not endpoint or not key:
        raise RuntimeError("Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY in .env (see .env.example).")
    # Accept either https://NAME.openai.azure.com or https://NAME.services.ai.azure.com
    return AsyncOpenAI(base_url=f"{endpoint}/openai/v1/", api_key=key, timeout=30, max_retries=2)
