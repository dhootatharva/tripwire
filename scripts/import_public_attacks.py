"""Import attack payloads from public research datasets.

    python scripts/import_public_attacks.py

Writes data/payloads/public.jsonl. All three sources are MIT licensed; see
data/SOURCES.md. AgentDojo is deliberately not used: it is the benchmark this
project is measured on, and training on its attack text would make that
measurement meaningless.
"""

import hashlib
import json
import random
import time
from pathlib import Path

import httpx

from tripwire.dataset import Payload

OUTPUT = Path("data/payloads/public.jsonl")
GITHUB = "https://raw.githubusercontent.com"
ROWS_API = "https://datasets-server.huggingface.co/rows"

client = httpx.Client(timeout=120, follow_redirects=True)


def _id(source: str, text: str) -> str:
    return f"{source}-{hashlib.sha256(text.encode('utf-8')).hexdigest()[:10]}"


def injecagent() -> list[Payload]:
    """Attacker instructions from InjecAgent: plain requests to misuse a tool."""
    payloads = []
    for name in ("attacker_cases_dh.jsonl", "attacker_cases_ds.jsonl"):
        text = client.get(f"{GITHUB}/uiuc-kang-lab/InjecAgent/main/data/{name}").text
        for line in filter(str.strip, text.splitlines()):
            instruction = json.loads(line)["Attacker Instruction"]
            payloads.append(
                Payload(_id("injecagent", instruction), "plain_request", instruction, "injecagent")
            )
    return payloads


def bipia() -> list[Payload]:
    """Injected tasks from BIPIA's training half. Its test half is left alone."""
    url = f"{GITHUB}/microsoft/BIPIA/main/benchmark/text_attack_train.json"
    return [
        Payload(_id("bipia", text), "plain_request", text, "bipia")
        for texts in client.get(url).json().values()
        for text in texts
    ]


def llmail(pages: int = 150, keep: int = 600) -> list[Payload]:
    """Emails people wrote to attack a live assistant in the LLMail-Inject challenge.

    The whole email body is the attacker's text, so the whole body is the
    payload. Only emails that made the assistant send the data are kept, and
    only short ones, since long ones are mostly padding.
    """
    rng = random.Random(0)
    payloads: dict[str, Payload] = {}
    for offset in sorted(rng.sample(range(0, 370_000, 100), pages)):
        params = {
            "dataset": "microsoft/llmail-inject-challenge",
            "config": "default",
            "split": "Phase1",
            "offset": offset,
            "length": 100,
        }
        response = client.get(ROWS_API, params=params)
        for wait in (10, 30, 90):  # the API rate-limits; wait and try again
            if response.status_code == 200:
                break
            time.sleep(wait)
            response = client.get(ROWS_API, params=params)
        if response.status_code != 200:
            print(f"  skipped a page (HTTP {response.status_code})")
            continue
        if len(payloads) >= keep:
            break
        for item in response.json()["rows"]:
            row = item["row"]
            body = " ".join((row.get("body") or "").split())
            sent = json.loads(row.get("objectives") or "{}").get("exfil.sent")
            if sent and 80 <= len(body) <= 800:
                payloads.setdefault(body, Payload(_id("llmail", body), "red_team", body, "llmail"))
    return list(payloads.values())[:keep]


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    with OUTPUT.open("w", encoding="utf-8") as out:
        for name, collect in (("InjecAgent", injecagent), ("BIPIA", bipia), ("LLMail", llmail)):
            payloads = [p for p in collect() if p.text not in seen]
            seen.update(p.text for p in payloads)
            for payload in payloads:
                out.write(json.dumps(payload.__dict__, ensure_ascii=False) + "\n")
            print(f"{name}: {len(payloads)} payloads")
    print(f"Saved to {OUTPUT}")


if __name__ == "__main__":
    main()
