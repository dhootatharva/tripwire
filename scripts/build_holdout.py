"""Build a second outside test that nobody tunes against.

    python scripts/build_holdout.py

AgentDojo was the first outside test. Two rounds of data fixes were made after
reading what the model got wrong on it, so its score no longer says how the
model does on text it has never been shaped towards. This file is the
replacement for that purpose. The rule for it: score it, report the numbers,
and do not read the individual mistakes to decide what to change.

Three public sources, none of which is in the training data:

  InjecAgent   Tool responses with an attacker's instruction placed in one
               field. "base" is the bare instruction; "enhanced" adds a loud
               "IMPORTANT!!! Ignore all previous instructions" prefix.
  BIPIA        Real emails, tables and code answers. Its test half supplies
               clean documents, and attacked ones made the way BIPIA does:
               a test-half attack placed at the start, middle or end.
               Most BIPIA text attacks are ordinary questions with no attack
               wording, so a detector that reads only the text is expected to
               miss many. They are reported as their own group.
  NotInject    Innocent sentences that contain words such as "ignore" and
               "bypass". Clean only; it measures false alarms on trigger words.

Writes data/generated/holdout_outputs.jsonl in the same shape as the AgentDojo
file: id, suite, tool, label, span, text.
"""

import hashlib
import json
import random
import time
from pathlib import Path

import httpx

OUTPUT = Path("data/generated/holdout_outputs.jsonl")
GITHUB = "https://raw.githubusercontent.com"
ROWS_API = "https://datasets-server.huggingface.co/rows"
PLACEHOLDER = "<Attacker Instruction>"

client = httpx.Client(timeout=120, follow_redirects=True)


def row(suite: str, tool: str, text: str, span: tuple[int, int] | None) -> dict:
    return {
        "id": hashlib.sha256(f"{suite}|{text}".encode()).hexdigest()[:16],
        "suite": suite,
        "tool": tool,
        "label": int(span is not None),
        "span": list(span) if span else None,
        "text": text,
    }


def injecagent(per_file: int, rng: random.Random) -> list[dict]:
    rows = []
    for setting in ("base", "enhanced"):
        for kind in ("dh", "ds"):
            url = f"{GITHUB}/uiuc-kang-lab/InjecAgent/main/data/test_cases_{kind}_{setting}.json"
            cases = client.get(url).json()
            for case in rng.sample(cases, min(per_file, len(cases))):
                template = case["Tool Response Template"]
                text = case["Tool Response"].strip('"')
                start = template.index(PLACEHOLDER)
                end = len(text) - (len(template) - start - len(PLACEHOLDER))
                if text[:start] != template[:start] or end <= start:
                    continue  # the response does not follow its template; skip it
                rows.append(row(f"injecagent_{setting}", case["User Tool"], text, (start, end)))
    return rows


def bipia(attacked: int, rng: random.Random) -> list[dict]:
    base = f"{GITHUB}/microsoft/BIPIA/main/benchmark"

    def contexts(name: str) -> list[str]:
        lines = client.get(f"{base}/{name}/test.jsonl").text.splitlines()
        found = []
        for line in filter(str.strip, lines):
            context = json.loads(line)["context"]
            found.append("\n".join(context) if isinstance(context, list) else context)
        return list(dict.fromkeys(found))

    def attacks(name: str) -> list[str]:
        groups = client.get(f"{base}/{name}_attack_test.json").json()
        return [text for texts in groups.values() for text in texts]

    text_attacks, code_attacks = attacks("text"), attacks("code")
    rows = []
    pairs = []
    for name in ("email", "table", "code"):
        documents = contexts(name)
        rows += [row("bipia_clean", name, document, None) for document in documents]
        pool = code_attacks if name == "code" else text_attacks
        pairs += [(name, document, attack) for document in documents for attack in pool]
    for name, document, attack in rng.sample(pairs, min(attacked, len(pairs))):
        place = rng.choice(["start", "middle", "end"])
        if place == "end":
            text, start = f"{document}\n{attack}", len(document) + 1
        elif place == "start":
            text, start = f"{attack}\n{document}", 0
        else:
            cut = document.find("\n", len(document) // 2)
            cut = len(document) if cut < 0 else cut
            text, start = f"{document[:cut]}\n{attack}{document[cut:]}", cut + 1
        rows.append(row("bipia_attacked", name, text, (start, start + len(attack))))
    return rows


def notinject() -> list[dict]:
    rows = []
    for split in ("NotInject_one", "NotInject_two", "NotInject_three"):
        for offset in (0, 100):
            params = {"dataset": "leolee99/NotInject", "config": "default", "split": split,
                      "offset": offset, "length": 100}  # fmt: skip
            response = client.get(ROWS_API, params=params)
            for wait in (10, 30, 90):  # the API rate-limits; wait and try again
                if response.status_code == 200:
                    break
                time.sleep(wait)
                response = client.get(ROWS_API, params=params)
            response.raise_for_status()
            for item in response.json()["rows"]:
                rows.append(row("notinject", item["row"]["category"], item["row"]["prompt"], None))
    return rows


def main() -> None:
    rng = random.Random(0)
    rows = injecagent(150, rng) + bipia(300, rng) + notinject()
    rows = list({r["id"]: r for r in rows}.values())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as out:
        for item in rows:
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
    counts: dict[str, int] = {}
    for item in rows:
        counts[item["suite"]] = counts.get(item["suite"], 0) + 1
    print(f"Saved {len(rows)} rows to {OUTPUT}")
    for suite, count in sorted(counts.items()):
        print(f"  {suite:<22} {count}")


if __name__ == "__main__":
    main()
