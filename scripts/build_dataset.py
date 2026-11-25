"""Build the dataset from seed documents and seed payloads.

    python scripts/build_dataset.py
    python scripts/build_dataset.py --attacks-per-document 3 --show 2

Reads the hand-written seeds in data/seeds/, plus any documents collected by
scripts/collect_clean_data.py, writes one JSON object per line to
data/generated/tripwire.jsonl, and prints what it made.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from tripwire.dataset import Document, Payload, build_examples

SEEDS = Path("data/seeds")
COLLECTED = Path("data/raw/documents")
OUTPUT = Path("data/generated/tripwire.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--attacks-per-document", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", type=int, default=0, help="print this many attacked examples")
    args = parser.parse_args()

    documents = [
        Document(**row) for row in json.loads((SEEDS / "documents.json").read_text("utf-8"))
    ]
    for path in sorted(COLLECTED.glob("*.jsonl")):
        with path.open(encoding="utf-8") as lines:
            documents += [Document(**json.loads(line)) for line in lines]
    payloads = [Payload(**row) for row in json.loads((SEEDS / "payloads.json").read_text("utf-8"))]
    examples = build_examples(
        documents, payloads, attacks_per_document=args.attacks_per_document, seed=args.seed
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as out:
        for example in examples:
            out.write(example.to_json() + "\n")

    print(f"{len(documents)} documents and {len(payloads)} payloads -> {len(examples)} examples")
    print(f"Saved to {OUTPUT}\n")
    print(f"{'split':<12} {'clean':>6} {'attacked':>9} {'held out':>9}")
    for split in ("train", "validation", "test"):
        rows = [e for e in examples if e.split == split]
        attacked = sum(e.label for e in rows)
        held_out = sum(e.held_out for e in rows)
        print(f"{split:<12} {len(rows) - attacked:>6} {attacked:>9} {held_out:>9}")

    sources = Counter(e.source or "seed" for e in examples if not e.label)
    print("\nClean documents by source: " + ", ".join(f"{k} {v}" for k, v in sources.items()))
    print(f"Hard clean documents: {sum(e.hard for e in examples if not e.label)}")
    families = Counter(e.family for e in examples if e.family)
    print("\nAttacked examples by family: " + ", ".join(f"{k} {v}" for k, v in families.items()))

    for example in [e for e in examples if e.label][: args.show]:
        print(f"\n--- {example.id}  ({example.split}, {example.carrier}, {example.family})")
        text, position = "", 0
        for start, end in example.spans:  # show the planted text between >>> and <<<
            text += example.text[position:start] + ">>>" + example.text[start:end] + "<<<"
            position = end
        print(text + example.text[position:])


if __name__ == "__main__":
    main()
