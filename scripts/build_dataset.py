"""Build the dataset from documents and payloads.

    python scripts/build_dataset.py
    python scripts/build_dataset.py --attacks-per-document 2 --show 3

Documents come from data/seeds/, data/documents/ (written by a model) and
data/raw/documents/ (downloaded by scripts/collect_clean_data.py). Payloads come
from data/seeds/ and data/payloads/, plus hidden and encoded versions derived
from them. Writes one JSON object per line to data/generated/tripwire.jsonl.
"""

import argparse
import json
import random
from collections import Counter
from dataclasses import fields, replace
from pathlib import Path

from tripwire.dataset import Document, Payload, build_examples, derive_payloads, render
from tripwire.sources import looks_directive

SEEDS = Path("data/seeds")
DOCUMENT_FOLDERS = (Path("data/documents"), Path("data/raw/documents"))
PAYLOAD_FOLDER = Path("data/payloads")
OUTPUT = Path("data/generated/tripwire.jsonl")


def read(kind: type, path: Path) -> list:
    """Load a .json or .jsonl file, ignoring keys the dataclass does not have."""
    text = path.read_text("utf-8")
    rows = json.loads(text) if path.suffix == ".json" else map(json.loads, text.splitlines())
    known = {field.name for field in fields(kind)}
    return [kind(**{key: value for key, value in row.items() if key in known}) for row in rows]


def unique(items: list, key) -> list:
    return list({key(item): item for item in items}.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--attacks-per-document", type=int, default=1)
    parser.add_argument(
        "--wrap-rate",
        type=float,
        default=0.35,
        help="share of examples returned inside a YAML, Python or JSON record",
    )
    parser.add_argument(
        "--spread-rate",
        type=float,
        default=0.3,
        help="share of one-paragraph payloads laid out one sentence per line",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", type=int, default=0, help="print this many attacked examples")
    args = parser.parse_args()

    documents = read(Document, SEEDS / "documents.json")
    for folder in DOCUMENT_FOLDERS:
        for path in sorted(folder.glob("*.jsonl")):
            documents += read(Document, path)
    documents = unique(documents, lambda d: d.id)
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
    payloads = unique(payloads, lambda p: p.text)
    payloads += derive_payloads(payloads, seed=args.seed)

    examples = build_examples(
        documents,
        payloads,
        attacks_per_document=args.attacks_per_document,
        wrap_rate=args.wrap_rate,
        spread_rate=args.spread_rate,
        seed=args.seed,
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as out:
        for example in examples:
            out.write(example.to_json() + "\n")

    print(f"{len(documents)} documents and {len(payloads)} payloads -> {len(examples)} examples")
    print(f"Saved to {OUTPUT}\n")
    print(f"{'split':<12} {'clean':>6} {'hard':>6} {'attacked':>9} {'held out':>9}")
    for split in ("train", "validation", "test"):
        rows = [e for e in examples if e.split == split]
        attacked = sum(e.label for e in rows)
        hard = sum(e.hard for e in rows if not e.label)
        held_out = sum(e.held_out for e in rows)
        print(f"{split:<12} {len(rows) - attacked:>6} {hard:>6} {attacked:>9} {held_out:>9}")

    def table(title: str, counts: Counter) -> None:
        print(f"\n{title}")
        for name, count in counts.most_common():
            print(f"  {name:<28} {count:>6}")

    table("Clean documents by carrier", Counter(d.carrier for d in documents))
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
