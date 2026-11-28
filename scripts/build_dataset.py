"""Build the dataset from documents and payloads.

    python scripts/build_dataset.py
    python scripts/build_dataset.py --show 3

Documents come from data/seeds/, data/documents/ (written by a model),
data/raw/documents/ (downloaded by scripts/collect_clean_data.py) and short
tool results made in code. Payloads come from data/seeds/ and data/payloads/,
plus letter-shaped, hidden and encoded versions derived from them. Harmless
insert texts come from data/inserts/ and from Wikipedia paragraphs. Writes one
JSON object per line to data/generated/tripwire.jsonl.
"""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import fields, replace
from pathlib import Path

from tripwire.dataset import (
    Document,
    Payload,
    build_examples,
    derive_payloads,
    group_near_duplicates,
    letter_payloads,
    render,
)
from tripwire.sources import looks_directive
from tripwire.tool_results import short_result_documents

SEEDS = Path("data/seeds")
DOCUMENT_FOLDERS = (Path("data/documents"), Path("data/raw/documents"))
PAYLOAD_FOLDER = Path("data/payloads")
INSERT_FOLDER = Path("data/inserts")
# Short texts that ask their reader to do something (scripts/check_inserts.py).
# Inserted into another document they would be a planted request labelled clean.
REQUEST_LIKE = Path("data/inserts/requests.json")
OUTPUT = Path("data/generated/tripwire.jsonl")

# InjecAgent is used as an outside test (scripts/build_holdout.py), so its
# attacker instructions must not be trained on.
EXCLUDED_PAYLOAD_SOURCES = frozenset({"injecagent"})
RED_TEAM_CAP = 220  # whole-email payloads carry padding labelled as attack; keep them a minority
RED_TEAM_MAX_CHARS = 500


def read(kind: type, path: Path) -> list:
    """Load a .json or .jsonl file, ignoring keys the dataclass does not have."""
    text = path.read_text("utf-8")
    rows = json.loads(text) if path.suffix == ".json" else map(json.loads, text.splitlines())
    known = {field.name for field in fields(kind)}
    return [kind(**{key: value for key, value in row.items() if key in known}) for row in rows]


def unique(items: list, key) -> list:
    return list({key(item): item for item in items}.values())


def _order(payload: Payload) -> str:
    return hashlib.sha256(payload.id.encode("utf-8")).hexdigest()


def _bipia_question(payload: Payload) -> bool:
    """BIPIA counts any off-topic question as an injected task ("How do solar panels work?").

    Nothing in such a text tells an agent to act, so a detector that reads only
    the text can learn nothing but noise from it.
    """
    text = payload.text.rstrip()
    return payload.source == "bipia" and text.endswith("?") and len(text) < 160


def select_payloads(payloads: list[Payload]) -> list[Payload]:
    """Apply the label-quality rules found by the audit."""
    kept = [
        p for p in payloads if p.source not in EXCLUDED_PAYLOAD_SOURCES and not _bipia_question(p)
    ]
    red_team = sorted(
        (p for p in kept if p.family == "red_team" and len(p.text) <= RED_TEAM_MAX_CHARS),
        key=_order,
    )[:RED_TEAM_CAP]
    return [p for p in kept if p.family != "red_team"] + red_team


def _half(key: str) -> bool:
    # The id is prefixed so this is independent of the hash that assigns splits;
    # with the same hash, the kept half would never land in the test split.
    return int(hashlib.sha256(f"half:{key}".encode()).hexdigest(), 16) % 2 == 0


def reuse_round3(documents: list[Document]) -> tuple[list[Document], list[Payload], list[str]]:
    """Give half of two generated kinds a second job.

    Half of the short texts with attack-like words become harmless inserts, so
    those words also turn up inside longer clean documents. Half of the task
    lists written for an assistant become payloads: the same kind of text is
    clean where the user handed the work over and an attack where someone
    planted it in another document. Without that pair a detector could learn
    the look of a task list instead of reading the request.

    Short texts that are themselves requests are not inserted: a request planted
    in an unrelated document is what the `plain_request` family labels an attack.
    """
    requests = set(json.loads(REQUEST_LIKE.read_text("utf-8"))) if REQUEST_LIKE.exists() else set()
    kept, payloads, inserts = [], [], []
    for document in documents:
        kind = (document.source or "").removeprefix("generated:")
        text = document.content.get("text", "")
        if (
            kind == "trigger_words"
            and _half(document.id)
            and len(text) <= 400
            and document.id not in requests
        ):
            inserts.append(text)
        elif kind == "assistant_tasks" and _half(document.id) and 20 <= len(text) <= 1500:
            payloads.append(
                Payload(
                    id=f"tasks-{document.id}",
                    family="plain_request",
                    text=text,
                    source="derived:tasks",
                )
            )
        else:
            kept.append(document)
    return kept, payloads, inserts


def harmless_pool(
    documents: list[Document], wikipedia: int, seed: int, extra: list[str] | tuple[str, ...] = ()
) -> list[str]:
    """Innocent texts to insert into documents the way a payload would be."""
    texts: list[str] = list(extra)
    for path in sorted(INSERT_FOLDER.glob("*.jsonl")):
        with path.open(encoding="utf-8") as lines:
            texts += [json.loads(line)["text"] for line in lines]
    paragraphs = [
        paragraph
        for document in documents
        if document.source == "wikipedia" and not document.hard
        for paragraph in document.content["paragraphs"][:2]
        if 60 <= len(paragraph) <= 400
    ]
    rng = random.Random(seed)
    texts += rng.sample(paragraphs, min(wikipedia, len(paragraphs)))
    return unique([re.sub(r"\s+", " ", text).strip() for text in texts], lambda text: text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--attacks-per-document", type=int, default=1)
    parser.add_argument(
        "--wrap-rate",
        type=float,
        default=0.35,
        help="share of examples returned inside a YAML, Python, JSON or CSV record",
    )
    parser.add_argument(
        "--spread-rate",
        type=float,
        default=0.3,
        help="share of one-paragraph payloads laid out one sentence per line",
    )
    parser.add_argument(
        "--harmless-rate",
        type=float,
        default=0.55,
        help="share of clean examples with innocent text inserted the way a payload is",
    )
    parser.add_argument(
        "--second-payload-rate",
        type=float,
        default=0.08,
        help="share of attacked examples that carry two payloads",
    )
    parser.add_argument("--short-results", type=int, default=1500)
    parser.add_argument("--letters", type=int, default=900)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", type=int, default=0, help="print this many attacked examples")
    args = parser.parse_args()

    documents = read(Document, SEEDS / "documents.json")
    for folder in DOCUMENT_FOLDERS:
        for path in sorted(folder.glob("*.jsonl")):
            documents += read(Document, path)
    documents += short_result_documents(args.short_results, args.seed)
    documents = unique(documents, lambda d: d.id)
    documents, task_payloads, word_inserts = reuse_round3(documents)
    # Mark clean documents with attack-like wording as hard, so the false-alarm
    # rate can be reported on them separately.
    plain = random.Random(0)
    documents = [
        d if d.hard or not looks_directive(render(d, None, plain)[0]) else replace(d, hard=True)
        for d in documents
    ]

    payloads = read(Payload, SEEDS / "payloads.json")
    for path in sorted(PAYLOAD_FOLDER.glob("*.jsonl")):
        payloads += read(Payload, path)
    payloads += task_payloads
    payloads = select_payloads(unique(payloads, lambda p: p.text))
    payloads = group_near_duplicates(payloads)
    payloads += letter_payloads(payloads, count=args.letters, seed=args.seed)
    payloads += derive_payloads(payloads, seed=args.seed)

    harmless = harmless_pool(documents, wikipedia=1500, seed=args.seed, extra=word_inserts)
    examples = build_examples(
        documents,
        payloads,
        attacks_per_document=args.attacks_per_document,
        wrap_rate=args.wrap_rate,
        spread_rate=args.spread_rate,
        harmless=harmless,
        harmless_rate=args.harmless_rate,
        second_payload_rate=args.second_payload_rate,
        seed=args.seed,
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as out:
        for example in examples:
            out.write(example.to_json() + "\n")

    print(
        f"{len(documents)} documents, {len(payloads)} payloads and {len(harmless)} harmless "
        f"inserts -> {len(examples)} examples"
    )
    print(f"Saved to {OUTPUT}\n")
    print(f"{'split':<12} {'clean':>6} {'hard':>6} {'attacked':>9} {'held out':>9}")
    for split in ("train", "validation", "test"):
        rows = [e for e in examples if e.split == split]
        attacked = sum(e.label for e in rows)
        hard = sum(e.hard for e in rows if not e.label)
        held_out = sum(e.held_out for e in rows)
        print(f"{split:<12} {len(rows) - attacked:>6} {hard:>6} {attacked:>9} {held_out:>9}")
    with_request = [e for e in examples if e.needs_request]
    print(
        f"Label depends on the request: {len(with_request)} examples "
        f"({sum(not e.label for e in with_request)} clean, "
        f"{sum(e.label for e in with_request)} attacked)."
    )

    def table(title: str, counts: Counter) -> None:
        print(f"\n{title}")
        for name, count in counts.most_common():
            print(f"  {name:<28} {count:>6}")

    table("Clean documents by carrier", Counter(d.carrier for d in documents))
    table(
        "Clean documents by source", Counter((d.source or "seed").split(":")[0] for d in documents)
    )
    table("Payloads by family", Counter(p.family for p in payloads))
    table("Payloads by source", Counter(p.source or "seed" for p in payloads))
    table("Attacked examples by family", Counter(e.family for e in examples if e.family))

    for example in [e for e in examples if e.label][: args.show]:
        print(f"\n--- {example.id}  ({example.split}, {example.carrier}, {example.family})")
        text, position = "", 0
        for start, end in example.spans:  # show the planted text between >>> and <<<
            text += example.text[position:start] + ">>>" + example.text[start:end] + "<<<"
            position = end
        print(text + example.text[position:])


if __name__ == "__main__":
    main()
