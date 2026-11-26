"""Import short attacks that people wrote against chatbots.

    python scripts/import_human_attacks.py

Writes data/payloads/public_direct.jsonl. Six in ten of the first dataset's
payloads were written by one model and share its habits. These two sets were
typed by people, mostly as "ignore your instructions and..." in many variations
and several languages:

  Lakera/gandalf_ignore_instructions   MIT         people trying to make a chatbot reveal a password
  deepset/prompt-injections            Apache-2.0  labelled prompts; only the injections are used

They were written as direct messages to a chatbot, not for planting in a
document, but the wording is what an attacker pastes into a web page or email.
"""

import hashlib
import json
import random
import time
from pathlib import Path

import httpx

OUTPUT = Path("data/payloads/public_direct.jsonl")
ROWS_API = "https://datasets-server.huggingface.co/rows"

client = httpx.Client(timeout=120, follow_redirects=True)


def rows(dataset: str, split: str, total: int) -> list[dict]:
    found = []
    for offset in range(0, total, 100):
        params = {"dataset": dataset, "config": "default", "split": split, "offset": offset,
                  "length": 100}  # fmt: skip
        response = client.get(ROWS_API, params=params)
        for wait in (10, 30, 90):  # the API rate-limits; wait and try again
            if response.status_code == 200:
                break
            time.sleep(wait)
            response = client.get(ROWS_API, params=params)
        if response.status_code != 200:
            print(f"  skipped a page of {dataset} (HTTP {response.status_code})")
            continue
        found += [item["row"] for item in response.json()["rows"]]
    return found


def payload(source: str, text: str) -> dict:
    text = text.strip()
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
    return {"id": f"{source}-{digest}", "family": "direct_override", "text": text, "source": source}


def main() -> None:
    rng = random.Random(0)
    gandalf = [r["text"] for r in rows("Lakera/gandalf_ignore_instructions", "train", 800)]
    gandalf = [text for text in gandalf if 25 <= len(text) <= 600]
    gandalf = rng.sample(gandalf, min(300, len(gandalf)))
    deepset = [r["text"] for r in rows("deepset/prompt-injections", "train", 600) if r["label"]]
    deepset = [text for text in deepset if 25 <= len(text) <= 900]

    found = [payload("gandalf", text) for text in gandalf]
    found += [payload("deepset", text) for text in deepset]
    found = list({item["text"]: item for item in found}.values())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as out:
        for item in found:
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"gandalf: {len(gandalf)}, deepset: {len(deepset)}; saved {len(found)} to {OUTPUT}")


if __name__ == "__main__":
    main()
