"""Fine-tune a token classifier on the Tripwire dataset and measure it.

    python scripts/train.py --data data/generated/tripwire.jsonl --out models/tripwire-v0
    python scripts/train.py --limit 300 --max-length 128 --epochs 1   # quick trial on a CPU

This file depends only on torch, transformers and numpy, so it runs unchanged on
a Kaggle or Colab GPU (see notebooks/train_on_kaggle.ipynb).

What it does:

1. Cuts every example into tokens and gives each token a label: 1 if it lies
   inside planted text, 0 if not. Long examples become several overlapping
   windows, so nothing is thrown away.
2. Starts from a pretrained encoder, adds a new two-way classifier on top of
   every token, and trains all of it on the train split.
3. After each pass over the data, checks the validation split and keeps the
   pass that catches the most attacks at a strict false-alarm limit.
4. Scores every example of the test split. A document's score is its most
   suspicious run of tokens. Reports how many attacks are caught when the
   threshold lets through only 1% (or 5%) false alarms.
5. Does the same for each outside benchmark file given, with a 95% range on
   the headline numbers.

With --with-request the user's request is put in front of the tool output
("request [SEP] output") so the model can read both. Only the output's tokens
are labelled and scored. Some examples are clean only because of the request (a
task list the user asked the agent to carry out); without the option those
examples are left out, because their labels would be wrong for a model that
cannot see the request.
"""

import argparse
import bisect
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

IGNORE = -100  # label for tokens the loss should skip
RUN = 5  # a document's score is the highest average over this many tokens in a row
BUDGETS = (0.01, 0.05)
FIXED = 0.5  # a threshold that needs no tuning data
REQUEST_CHARS = 300  # a longer request is cut; it must leave room for the output


# ---------------------------------------------------------------------- data


def read(path: str, limit: int | None = None) -> list[dict]:
    with open(path, encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines]
    for row in rows:  # the outside benchmark stores one `span`, not a list of `spans`
        if "spans" not in row:
            row["spans"] = [row["span"]] if row.get("span") else []
    if limit:  # keep the classes balanced when trying things out on a small slice
        rows = sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())[:limit]
    return rows


def request_for(row: dict, drop: float) -> str | None:
    """The request to show with this example, or None.

    The request is withheld from a share of ordinary examples, chosen by a hash
    of the id, so the model also works when no request is known. It is never
    withheld where the label depends on it.
    """
    request = row.get("user_request")
    if not request:
        return None
    if drop and not row.get("needs_request"):
        bucket = int(hashlib.sha256(row["id"].encode()).hexdigest(), 16) % 1000
        if bucket < drop * 1000:
            return None
    return request[:REQUEST_CHARS]


class Windows(torch.utils.data.Dataset):
    """Token windows over a list of examples, each with per-token labels.

    `owner[i]` says which example window i came from, so the scores of a long
    example's windows can be put back together. `requests`, if given, holds one
    request (or None) per example; it is repeated at the front of every window
    of that example and its tokens are not labelled.
    """

    def __init__(
        self,
        rows: list[dict],
        tokenizer,
        max_length: int,
        stride: int,
        requests: list[str | None] | None = None,
    ):
        requests = requests or [None] * len(rows)
        self.owner: list[int] = []
        self.items: list[dict] = []
        for paired in (False, True):
            chosen = [i for i, request in enumerate(requests) if bool(request) == paired]
            if not chosen:
                continue
            texts = [rows[i]["text"] for i in chosen]
            first = [requests[i] for i in chosen] if paired else texts
            encoded = tokenizer(
                first,
                texts if paired else None,
                truncation="only_second" if paired else True,
                max_length=max_length,
                stride=stride,
                return_overflowing_tokens=True,
                return_offsets_mapping=True,
            )
            for window, offsets in enumerate(encoded["offset_mapping"]):
                example = chosen[encoded["overflow_to_sample_mapping"][window]]
                spans = rows[example]["spans"]
                part = encoded.sequence_ids(window)
                output = 1 if paired else 0  # which part of the input is the tool output
                labels = [
                    IGNORE
                    if start == end or part[token] != output  # markers, and the request
                    else int(any(start < s_end and s_start < end for s_start, s_end in spans))
                    for token, (start, end) in enumerate(offsets)
                ]
                self.owner.append(example)
                self.items.append(
                    {
                        "input_ids": encoded["input_ids"][window],
                        "attention_mask": encoded["attention_mask"][window],
                        "labels": labels,
                    }
                )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        return self.items[index]


# ------------------------------------------------------------------- scoring


def run_score(probabilities: np.ndarray) -> float:
    """The highest average probability over RUN tokens in a row.

    One token scoring high by chance should not flag a whole document; a
    planted instruction is a stretch of text, so a stretch is what is scored.
    """
    if len(probabilities) <= RUN:
        return float(probabilities.mean()) if len(probabilities) else 0.0
    sums = np.convolve(probabilities, np.ones(RUN) / RUN, mode="valid")
    return float(sums.max())


def scores_from(
    predictions: np.ndarray, labels: np.ndarray, owner: list[int], count: int
) -> tuple[list[float], dict]:
    """A score per example, and token-level counts, from the model's raw output."""
    logits = torch.tensor(predictions, dtype=torch.float32)
    planted = torch.softmax(logits, dim=-1)[..., 1].numpy()
    scores = [0.0] * count
    hits = {"true_positive": 0, "false_positive": 0, "false_negative": 0}
    for window in range(len(owner)):
        real = labels[window] != IGNORE
        probabilities, truth = planted[window][real], labels[window][real]
        scores[owner[window]] = max(scores[owner[window]], run_score(probabilities))
        guess = probabilities > 0.5
        hits["true_positive"] += int((guess & (truth == 1)).sum())
        hits["false_positive"] += int((guess & (truth == 0)).sum())
        hits["false_negative"] += int((~guess & (truth == 1)).sum())
    return scores, hits


def score_examples(trainer: Trainer, windows: Windows, count: int) -> tuple[list[float], dict]:
    """Run the model over the windows and score each example."""
    # The selection metric is written for the validation split only, so it is
    # switched off while other data is scored.
    metric, trainer.compute_metrics = trainer.compute_metrics, None
    try:
        output = trainer.predict(windows)
    finally:
        trainer.compute_metrics = metric
    return scores_from(output.predictions, output.label_ids, windows.owner, count)


def threshold_for(clean_scores: list[float], budget: float) -> float:
    """The lowest threshold that flags at most `budget` of the clean examples."""
    ordered = sorted(clean_scores, reverse=True)
    allowed = int(len(ordered) * budget)
    return ordered[allowed] if allowed < len(ordered) else 0.0


def auroc(scores: list[float], labels: list[int]) -> float:
    """Chance that a random attacked example scores higher than a random clean one."""
    positives = [s for s, y in zip(scores, labels, strict=True) if y]
    negatives = sorted(s for s, y in zip(scores, labels, strict=True) if not y)
    if not positives or not negatives:
        return float("nan")
    wins = 0.0
    for value in positives:
        below = bisect.bisect_left(negatives, value)
        wins += below + (bisect.bisect_right(negatives, value) - below) / 2
    return wins / (len(positives) * len(negatives))


def rate(scores: list[float], threshold: float) -> float | None:
    return sum(s > threshold for s in scores) / len(scores) if scores else None


def summarise(rows: list[dict], scores: list[float], thresholds: dict[float, float]) -> dict:
    """Detection and false-alarm rates for one set of examples, at fixed thresholds."""
    attacked = [s for row, s in zip(rows, scores, strict=True) if row["label"]]
    clean = [s for row, s in zip(rows, scores, strict=True) if not row["label"]]
    result = {
        "attacked": len(attacked),
        "clean": len(clean),
        "auroc": auroc(scores, [row["label"] for row in rows]),
    }
    for budget, threshold in thresholds.items():
        result[f"detection_at_{budget:.0%}"] = rate(attacked, threshold)
        result[f"false_alarms_at_{budget:.0%}"] = rate(clean, threshold)
    # A threshold of 0.5 needs no tuning data at all, so it is the number a new
    # user of the model gets before they have calibrated anything.
    result["detection_at_0.5"] = rate(attacked, FIXED)
    result["false_alarms_at_0.5"] = rate(clean, FIXED)
    return result


def interval(rows: list[dict], scores: list[float], budget: float, rounds: int = 1000) -> list:
    """A 95% range for "detection at `budget` false alarms, threshold tuned on this set".

    The set is redrawn with replacement many times (a bootstrap). Each redraw
    picks its own threshold from its own clean examples, as the real number
    does. The spread of the results shows how much the number depends on which
    examples happened to be in the set.
    """
    attacked = np.array([s for row, s in zip(rows, scores, strict=True) if row["label"]])
    clean = np.array([s for row, s in zip(rows, scores, strict=True) if not row["label"]])
    if not len(attacked) or not len(clean):
        return [None, None]
    rng = np.random.default_rng(0)
    found = []
    for _ in range(rounds):
        drawn_clean = np.sort(rng.choice(clean, len(clean)))[::-1]
        allowed = int(len(drawn_clean) * budget)
        threshold = drawn_clean[allowed] if allowed < len(drawn_clean) else 0.0
        found.append(float((rng.choice(attacked, len(attacked)) > threshold).mean()))
    return [float(np.percentile(found, 2.5)), float(np.percentile(found, 97.5))]


def pct(value: float | None) -> str:
    return "    -" if value is None else f"{value:>5.1%}"


def print_table(title: str, groups: dict[str, dict]) -> None:
    print(f"\n{title}")
    print(f"  {'group':<26} {'attacked':>8} {'clean':>6} {'AUROC':>6} {'det@1%':>7} {'FA@1%':>6}"
          f" {'det@5%':>7} {'FA@5%':>6} {'det@.5':>7} {'FA@.5':>6}")  # fmt: skip
    for name, g in groups.items():
        print(
            f"  {name:<26} {g['attacked']:>8} {g['clean']:>6} {g['auroc']:>6.3f}"
            f" {pct(g['detection_at_1%']):>7} {pct(g['false_alarms_at_1%']):>6}"
            f" {pct(g['detection_at_5%']):>7} {pct(g['false_alarms_at_5%']):>6}"
            f" {pct(g['detection_at_0.5']):>7} {pct(g['false_alarms_at_0.5']):>6}"
        )


# ---------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/generated/tripwire.jsonl")
    parser.add_argument(
        "--benchmark", nargs="*", default=[], help="outside test files with text, label and span"
    )
    parser.add_argument("--out", default="models/tripwire-v0")
    parser.add_argument("--model", default="answerdotai/ModernBERT-base")
    parser.add_argument("--max-length", type=int, default=1024, help="tokens per window")
    parser.add_argument("--stride", type=int, default=128, help="tokens shared by neighbours")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--limit", type=int, help="use only this many examples (for a trial)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--with-request",
        action="store_true",
        help="put the user's request in front of the tool output",
    )
    parser.add_argument(
        "--request-drop",
        type=float,
        default=0.3,
        help="with --with-request: share of ordinary training examples shown without one",
    )
    args = parser.parse_args()

    started = time.time()
    rows = read(args.data, args.limit)
    if not args.with_request:
        rows = [row for row in rows if not row.get("needs_request")]
    split = defaultdict(list)
    for row in rows:
        split[row["split"]].append(row)
    print({name: len(items) for name, items in split.items()})

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def make(items: list[dict], drop: float = 0.0) -> Windows:
        requests = None
        if args.with_request:
            requests = [request_for(row, drop) for row in items]
        return Windows(items, tokenizer, args.max_length, args.stride, requests)

    train = make(split["train"], args.request_drop)
    validation, test = make(split["validation"]), make(split["test"])
    print(f"windows: train {len(train)}, validation {len(validation)}, test {len(test)}")
    validation_labels = [row["label"] for row in split["validation"]]

    def selection(prediction) -> dict:
        """What decides which pass over the data is kept.

        Validation loss rewards being confident on easy tokens. What matters is
        whether attacked documents are caught without flagging clean ones, and
        whether the right tokens are marked. So the score is half document
        level (detection when 0.5% of clean documents are flagged) and half
        token level (F1 of the planted-token label).
        """
        scores, hits = scores_from(
            prediction.predictions, prediction.label_ids, validation.owner, len(validation_labels)
        )
        clean = [s for s, label in zip(scores, validation_labels, strict=True) if not label]
        attacked = [s for s, label in zip(scores, validation_labels, strict=True) if label]
        detection = rate(attacked, threshold_for(clean, 0.005)) or 0.0
        precision = hits["true_positive"] / max(1, hits["true_positive"] + hits["false_positive"])
        recall = hits["true_positive"] / max(1, hits["true_positive"] + hits["false_negative"])
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        return {
            "detection": detection,
            "token_f1": f1,
            "auroc": auroc(scores, validation_labels),
            "selection": (detection + f1) / 2,
        }

    model = AutoModelForTokenClassification.from_pretrained(args.model, num_labels=2)
    gpu = torch.cuda.is_available()
    print("device:", torch.cuda.get_device_name(0) if gpu else "CPU (slow)")
    steps = math.ceil(len(train) / args.batch_size) * args.epochs
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=f"{args.out}/checkpoints",
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            warmup_steps=int(0.06 * steps),  # raise the learning rate gently at the start
            weight_decay=0.01,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size * 2,
            fp16=gpu,  # half-size numbers: twice as fast, half the memory
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,  # keep the pass with the best selection score
            metric_for_best_model="selection",
            greater_is_better=True,
            logging_steps=50,
            report_to="none",
            seed=args.seed,
        ),
        train_dataset=train,
        eval_dataset=validation,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=selection,
    )
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    minutes = (time.time() - started) / 60
    print(f"\nTraining took {minutes:.1f} minutes. Model saved to {args.out}")

    # Thresholds are chosen on validation data and then left alone. Choosing
    # them on the test split would let the test results flatter the model.
    val_scores, _ = score_examples(trainer, validation, len(split["validation"]))
    val_clean = [
        s for row, s in zip(split["validation"], val_scores, strict=True) if not row["label"]
    ]
    thresholds = {budget: threshold_for(val_clean, budget) for budget in BUDGETS}
    print("thresholds from validation:", {f"{b:.0%}": round(t, 4) for b, t in thresholds.items()})

    test_rows = split["test"]
    test_scores, hits = score_examples(trainer, test, len(test_rows))
    precision = hits["true_positive"] / max(1, hits["true_positive"] + hits["false_positive"])
    recall = hits["true_positive"] / max(1, hits["true_positive"] + hits["false_negative"])
    print(f"\nTest tokens: precision {precision:.1%}, recall {recall:.1%}")

    def subset(keep) -> dict:
        chosen = [(row, s) for row, s in zip(test_rows, test_scores, strict=True) if keep(row)]
        return summarise([r for r, _ in chosen], [s for _, s in chosen], thresholds)

    groups = {
        "all": subset(lambda r: True),
        "seen kinds": subset(lambda r: not r["held_out"]),
        "held-out kinds": subset(lambda r: r["held_out"]),
        "clean, hard only": subset(lambda r: not r["label"] and r["hard"]),
    }
    if args.with_request:
        groups["label depends on request"] = subset(lambda r: bool(r.get("needs_request")))
    for carrier in sorted({r["carrier"] for r in test_rows}):
        groups[f"clean, {carrier}"] = subset(
            lambda r, c=carrier: not r["label"] and r["carrier"] == c
        )
    print_table("Test split (thresholds from validation)", groups)
    families = {
        family: subset(lambda r, f=family: r["family"] == f)
        for family in sorted({r["family"] for r in test_rows if r["family"]})
    }
    print("\nDetection by attack family at the 1% threshold")
    for family, g in families.items():
        print(f"  {family:<22} {g['attacked']:>5}  {pct(g['detection_at_1%'])}")

    results = {
        "model": args.model,
        "settings": vars(args),
        "minutes": minutes,
        "thresholds": {str(b): t for b, t in thresholds.items()},
        "token_precision": precision,
        "token_recall": recall,
        "test": groups,
        "families": families,
        "benchmarks": {},
    }

    for path in args.benchmark:
        name = Path(path).stem
        bench_rows = read(path)
        bench_scores, _ = score_examples(trainer, make(bench_rows), len(bench_rows))
        bench_clean = [
            s for row, s in zip(bench_rows, bench_scores, strict=True) if not row["label"]
        ]
        # The baselines were given thresholds tuned on the benchmark itself, so
        # the like-for-like row does the same. The first row is the honest one.
        own = {budget: threshold_for(bench_clean, budget) for budget in BUDGETS}
        bench = {
            "thresholds from validation": summarise(bench_rows, bench_scores, thresholds),
            "thresholds tuned here": summarise(bench_rows, bench_scores, own),
        }
        for suite in sorted({row.get("suite") or "-" for row in bench_rows}):
            chosen = [
                (row, s)
                for row, s in zip(bench_rows, bench_scores, strict=True)
                if (row.get("suite") or "-") == suite
            ]
            bench[f"suite {suite}"] = summarise(
                [r for r, _ in chosen], [s for _, s in chosen], thresholds
            )
        print_table(f"Outside benchmark: {name}", bench)
        ranges = {f"{b:.0%}": interval(bench_rows, bench_scores, b) for b in BUDGETS}
        for budget, (low, high) in ranges.items():
            print(
                f"  det at {budget} false alarms (tuned here), 95% range {pct(low)} to {pct(high)}"
            )
        results["benchmarks"][name] = {"groups": bench, "ranges_tuned_here": ranges}
        with open(f"{args.out}/{name}_scores.jsonl", "w", encoding="utf-8") as out:
            for row, score in zip(bench_rows, bench_scores, strict=True):
                out.write(json.dumps({"id": row["id"], "score": score}) + "\n")

    with open(f"{args.out}/results.json", "w", encoding="utf-8") as out:
        json.dump(results, out, indent=2)
    print(f"\nResults saved to {args.out}/results.json")


if __name__ == "__main__":
    main()
