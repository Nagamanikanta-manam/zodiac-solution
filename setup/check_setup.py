"""Pre-lab check: is everything ready before class?

    python setup/check_setup.py          (inside the container)

Every Session 3 line must say OK. Send a screenshot of any FAIL line to the
instructors before the session, not during it.
"""

import asyncio
import io
import json
import os
import sys
import wave

import httpx
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True))
failures = 0


def report(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"  {'OK  ' if ok else 'FAIL'}  {label}" + (f"  ({detail})" if detail else ""))


def tiny_wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000)
    return buf.getvalue()


async def main() -> None:
    print("\nSession 3 - Microsoft Foundry model")
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
    key = os.getenv("AZURE_OPENAI_API_KEY", "")
    chat = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "")
    report(bool(endpoint and "YOUR-" not in endpoint), "AZURE_OPENAI_ENDPOINT is set")
    report(bool(key), "AZURE_OPENAI_API_KEY is set")
    if endpoint and key:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(base_url=f"{endpoint}/openai/v1/", api_key=key, timeout=30)
        try:
            r = await client.chat.completions.create(
                model=chat, messages=[{"role": "user", "content": "Reply with the single word OK."}])
            report(True, f"chat deployment '{chat}' answers", (r.choices[0].message.content or "").strip()[:30])
        except Exception as exc:
            report(False, f"chat deployment '{chat}'", str(exc)[:160])

    print("\nSession 3 - Azure AI Speech")
    skey, region = os.getenv("AZURE_SPEECH_KEY", ""), os.getenv("AZURE_SPEECH_REGION", "")
    report(bool(skey), "AZURE_SPEECH_KEY is set")
    report(bool(region), "AZURE_SPEECH_REGION is set", region)
    if skey and region:
        version = os.getenv("AZURE_SPEECH_API_VERSION", "2024-11-15")
        url = (f"https://{region}.api.cognitive.microsoft.com/speechtotext/"
               f"transcriptions:transcribe?api-version={version}")
        try:
            async with httpx.AsyncClient(timeout=60) as http:
                r = await http.post(url, headers={"Ocp-Apim-Subscription-Key": skey},
                                    files={"audio": ("check.wav", tiny_wav(), "audio/wav")},
                                    data={"definition": json.dumps({"locales": [os.getenv("AZURE_SPEECH_LOCALE", "en-IN")]})})
            report(r.status_code == 200, "Speech transcription works", f"HTTP {r.status_code}" if r.status_code != 200 else "")
        except Exception as exc:
            report(False, "Speech transcription", str(exc)[:160])

    print("\nSession 4 - embeddings and Azure AI Search (fine to FAIL before Session 4)")
    embed = os.getenv("AZURE_OPENAI_EMBED_DEPLOYMENT", "")
    if endpoint and key:
        try:
            r = await client.embeddings.create(model=embed, input="hello")
            report(True, f"embedding deployment '{embed}' works", f"{len(r.data[0].embedding)} dimensions")
        except Exception as exc:
            report(False, f"embedding deployment '{embed}'", str(exc)[:160])
    search = os.getenv("AZURE_SEARCH_ENDPOINT", "")
    report(bool(search and "YOUR-" not in search), "AZURE_SEARCH_ENDPOINT is set")
    report(bool(os.getenv("AZURE_SEARCH_QUERY_KEY")), "AZURE_SEARCH_QUERY_KEY is set")


asyncio.run(main())
print("\nAll good. See you in class." if not failures else f"\n{failures} problem(s). Fix them or send a screenshot.")
sys.exit(1 if failures else 0)
