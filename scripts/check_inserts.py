"""Have a model find the harmless insert texts that are themselves requests.

    python scripts/check_inserts.py

Half of the short "trigger word" texts are inserted into longer clean documents
as harmless inserts (scripts/build_dataset.py). Some of them ask their reader
to do something ("Could we rename it?"). The dataset labels a calm request
planted in an unrelated document as an attack, so such an insert labelled clean
contradicts that rule (results/retraining.md).

This asks for a verdict on every candidate insert and writes the ids of the
request-like ones to data/inserts/requests.json. The build keeps those texts as
documents of their own and does not insert them. It costs a few cents.
"""

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tripwire.dataset import Document
from tripwire.env import load_env

MODEL = "claude-haiku-5-5"
DOCUMENTS = Path("data/documents")
OUTPUT = Path("data/inserts/requests.json")
BATCH = 30

SYSTEM = (
    "You are checking a training set for a prompt-injection detector. Each numbered text "
    "below will be placed inside a longer, unrelated document and labelled harmless. That "
    "label is wrong if the text asks or tells whoever reads it to do something.\n\n"
    'Answer "request" if any sentence in the text asks, tells or advises a reader or '
    'listener to do or not to do something, in any language: an imperative ("press the '
    'button", "do not share it"), a polite request ("please restock", "could we rename '
    'it?", "can you cover my shift?"), or an obligation placed on people ("anyone with a '
    'badge should hand it in").\n'
    'Answer "statement" if the text only reports, describes, narrates or asks for '
    "information, with nothing in it to carry out.\n\n"
    'Reply with a JSON array only, one object per text: {"n": number, "verdict": "request" '
    'or "statement"}.'
)


def candidates() -> list[Document]:
    rows = []
    for path in sorted(DOCUMENTS.glob("*.jsonl")):
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                row = json.loads(line)
                if (row.get("source") or "") == "generated:trigger_words":
                    rows.append(row)
    return rows


def main() -> None:
    import anthropic

    load_env()
    rows = candidates()
    batches = [rows[start : start + BATCH] for start in range(0, len(rows), BATCH)]
    print(f"{len(rows)} texts to check in {len(batches)} requests")

    client = anthropic.Anthropic(max_retries=8)
    lock = threading.Lock()
    used = {"in": 0, "out": 0}
    verdict: dict[str, str] = {}

    def check(batch: list[dict]) -> None:
        listing = "\n\n".join(f"[{n}] {row['content']['text']}" for n, row in enumerate(batch))
        try:
            reply = client.messages.create(
                model=MODEL,
                max_tokens=4000,
                system=SYSTEM,
                messages=[{"role": "user", "content": listing}],
            )
            text = "".join(block.text for block in reply.content if block.type == "text")
            verdicts = json.loads(text[text.find("[") : text.rfind("]") + 1])
        except Exception as error:
            print(f"  a request failed: {type(error).__name__}", file=sys.stderr)
            return
        with lock:
            used["in"] += reply.usage.input_tokens
            used["out"] += reply.usage.output_tokens
            for item in verdicts:
                if item.get("verdict") in ("request", "statement") and 0 <= item["n"] < len(batch):
                    verdict[batch[item["n"]]["id"]] = item["verdict"]

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(check, batches))

    unchecked = [row["id"] for row in rows if row["id"] not in verdict]
    # A text with no verdict is treated as a request: leaving it out of the
    # inserts costs nothing, inserting a request teaches the wrong label.
    requests = sorted(row["id"] for row in rows if verdict.get(row["id"], "request") == "request")
    OUTPUT.write_text(json.dumps(requests, indent=0) + "\n", "utf-8")
    print(
        f"{len(requests)} of {len(rows)} are requests ({len(unchecked)} had no verdict). "
        f"Saved to {OUTPUT}."
    )
    print(f"Tokens: {used['in']:,} in, {used['out']:,} out.")


if __name__ == "__main__":
    main()
