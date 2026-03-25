from __future__ import annotations

import json
import os
import re
from pathlib import Path

import requests
from dotenv import load_dotenv


GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
BASE_DIR = Path(__file__).resolve().parent.parent
SECRETS_PATH = BASE_DIR / ".streamlit" / "secrets.toml"


def load_api_key() -> tuple[str | None, str]:
    load_dotenv()

    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        env_key = os.getenv(name)
        if env_key:
            return env_key, f".env/environment ({name})"

    if SECRETS_PATH.exists():
        content = SECRETS_PATH.read_text(encoding="utf-8")
        match = re.search(r'^\s*(GEMINI_API_KEY|GOOGLE_API_KEY)\s*=\s*["\'](.+?)["\']\s*$', content, re.MULTILINE)
        if match:
            return match.group(2), f"streamlit secrets ({match.group(1)})"

    return None, "missing"


def main() -> None:
    api_key, source = load_api_key()
    print(f"API key source: {source}")

    if not api_key:
        print("Gemini API key not found.")
        return

    headers = {
        "x-goog-api-key": api_key,
        "content-type": "application/json",
    }
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": "Reply with exactly: GEMINI_CONNECTION_OK",
                    }
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 50,
        },
    }

    try:
        response = requests.post(
            GEMINI_API_URL,
            headers=headers,
            json=payload,
            timeout=60,
        )
        print(f"HTTP status: {response.status_code}")
        response.raise_for_status()

        body = response.json()
        text_blocks = []
        for candidate in body.get("candidates", []):
            content = candidate.get("content", {})
            for part in content.get("parts", []):
                if isinstance(part, dict) and "text" in part:
                    text_blocks.append(part.get("text", ""))
        reply = "\n".join(text_blocks).strip()

        print("Gemini reply:")
        print(reply)
        print("\nRaw response:")
        print(json.dumps(body, indent=2))

    except requests.HTTPError:
        print("HTTP error body:")
        print(response.text)
    except Exception as exc:
        print(f"Request failed: {exc}")


if __name__ == "__main__":
    main()
