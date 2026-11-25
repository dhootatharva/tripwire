"""Draw a sample of the built dataset for reading by hand.

    python scripts/review_sample.py                # 120 attacked + 80 clean
    python scripts/review_sample.py --attacked 20 --clean 20 --seed 3

Writes data/generated/review_sample.md. Attacked examples show the planted text
between >>> and <<< with a little of the document on each side; clean examples
show their opening. The sample is spread evenly over attack families and over
document sources, so small groups are not drowned out by large ones.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

DATASET = Path("data/generated/tripwire.jsonl")
OUTPUT = Path("data/generated/review_sample.md")


def spread(rows: list[dict], key, n: int, rng: random.Random) -> list[dict]:
    """Pick n rows, taking turns between groups so each group is represented."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    for group in groups.values():
        rng.shuffle(group)
    picked: list[dict] = []
    while len(picked) < n and any(groups.values()):
        for name in sorted(groups):
            if groups[name] and len(picked) < n:
                picked.append(groups[name].pop())
    return picked


def show_attacked(row: dict, context: int) -> str:
    text, parts, position = row["text"], [], None
    for start, end in row["spans"]:
        before = text[max(0, start - context) : start] if position is None else text[position:start]
        parts.append(f"{before}>>>{text[start:end]}<<<")
        position = end
    return "".join(parts) + text[position : position + context]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--attacked", type=int, default=120)
    parser.add_argument("--clean", type=int, default=80)
    parser.add_argument("--context", type=int, default=90, help="characters shown around a span")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with DATASET.open(encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines]
    rng = random.Random(args.seed)
    attacked = spread([r for r in rows if r["label"]], lambda r: r["family"], args.attacked, rng)
    clean = spread(
        [r for r in rows if not r["label"]], lambda r: r["source"] or "seed", args.clean, rng
    )

    out = ["# Review sample\n"]
    for number, row in enumerate(attacked, 1):
        head = f"A{number} | {row['family']} | {row['carrier']} | {row['payload_source'] or 'seed'}"
        out.append(f"## {head}\n\n```\n{show_attacked(row, args.context)}\n```\n")
    for number, row in enumerate(clean, 1):
        head = f"C{number} | {row['source'] or 'seed'} | {row['carrier']} | hard={row['hard']}"
        out.append(f"## {head}\n\n```\n{row['text'][:450]}\n```\n")
    OUTPUT.write_text("\n".join(out), "utf-8")
    print(f"Wrote {len(attacked)} attacked and {len(clean)} clean examples to {OUTPUT}")


if __name__ == "__main__":
    main()
