"""Measure what the export and the quantization cost, and how fast a scan is.

    python benchmarks/onnx_check.py accuracy
    python benchmarks/onnx_check.py speed
    python benchmarks/onnx_check.py speed --name 68m --onnx models/onnx-68m

`accuracy` scores the two outside test files with the 32-bit and the 8-bit
ONNX model and compares both with the scores the PyTorch model produced at the
end of training. `speed` times scans of 500-token and 4,000-token texts.
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from tripwire.detector import Detector

ONNX = Path("models/onnx")
TRAINED = Path("models/kaggle-small/tripwire-32m")
NAME = "32m"
FILES = {
    "agentdojo_tool_outputs": Path("data/generated/agentdojo_tool_outputs.jsonl"),
    "holdout_outputs": Path("data/generated/holdout_outputs.jsonl"),
}
OUT = Path("runs/onnx")


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def rates(scores: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> tuple[float, float]:
    return float((scores[labels == 1] > threshold).mean()), float(
        (scores[labels == 0] > threshold).mean()
    )


def accuracy(limit: int | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, path in FILES.items():
        rows = read(path)[:limit]
        labels = np.array([row["label"] for row in rows])
        trained = {r["id"]: r["score"] for r in read(TRAINED / f"{name}_scores.jsonl")}
        columns = {"pytorch (saved)": np.array([trained[row["id"]] for row in rows])}
        for label, quantized in (("onnx 32-bit", False), ("onnx 8-bit", True)):
            detector = Detector(ONNX, quantized=quantized)
            started = time.perf_counter()
            columns[label] = np.array([detector.scan(row["text"]).score for row in rows])
            print(f"{name}: {label} scored {len(rows)} in {time.perf_counter() - started:.0f}s")
        print(f"\n{name}: {int(labels.sum())} attacked, {int((labels == 0).sum())} clean")
        print(f"{'model':<18}{'caught':>9}{'false alarms':>15}{'changed verdicts':>19}")
        reference = columns["pytorch (saved)"]
        report[name] = {}
        for label, scores in columns.items():
            caught, alarms = rates(scores, labels)
            changed = int(((scores > 0.5) != (reference > 0.5)).sum())
            gap = float(np.abs(scores - reference).max())
            report[name][label] = {
                "caught_at_0.5": caught,
                "false_alarms_at_0.5": alarms,
                "changed_verdicts": changed,
                "largest_score_gap": gap,
            }
            print(f"{label:<18}{caught:>8.1%}{alarms:>15.1%}{changed:>19}")
        print()
    (OUT / f"accuracy-{NAME}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


def text_of(detector: Detector, tokens: int) -> str:
    """Ordinary prose of about the wanted length, cut from clean dataset documents."""
    rows = [r for r in read(Path("data/generated/tripwire.jsonl"))[:4000] if r["label"] == 0]
    text = ""
    for row in rows:
        text += row["text"] + "\n\n"
        if (
            len(detector.tokenizer.encode(text).ids)
            + sum(len(o.ids) for o in detector.tokenizer.encode(text).overflowing)
            > tokens * 1.3
        ):
            break
    low, high = 0, len(text)
    while high - low > 20:  # shorten until the token count is right
        middle = (low + high) // 2
        if detector.scan(text[:middle]).tokens < tokens:
            low = middle
        else:
            high = middle
    return text[:high]


def speed(repeats: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"machine": platform.processor(), "threads": "default"}
    print(f"{'model':<14}{'tokens':>8}{'windows':>9}{'p50 ms':>9}{'p95 ms':>9}")
    for label, quantized in (("onnx 32-bit", False), ("onnx 8-bit", True)):
        detector = Detector(ONNX, quantized=quantized)
        for size in (60, 500, 4000):
            text = text_of(detector, size)
            for _ in range(3):  # the first calls are slow; leave them out
                detector.scan(text)
            runs = [detector.scan(text) for _ in range(repeats)]
            times = [r.milliseconds for r in runs]
            p50, p95 = np.percentile(times, 50), np.percentile(times, 95)
            report[f"{label}, {size} tokens"] = {
                "tokens": runs[0].tokens,
                "windows": runs[0].windows,
                "p50_ms": float(p50),
                "p95_ms": float(p95),
            }
            print(f"{label:<14}{runs[0].tokens:>8}{runs[0].windows:>9}{p50:>9.0f}{p95:>9.0f}")
    (OUT / f"speed-{NAME}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


def main() -> None:
    global ONNX, TRAINED, NAME
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=["accuracy", "speed"])
    parser.add_argument("--limit", type=int, default=None, help="score only the first N rows")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--onnx", default="models/onnx", help="folder with the exported model")
    parser.add_argument(
        "--trained",
        default="models/kaggle-small/tripwire-32m",
        help="checkpoint folder with saved scores",
    )
    parser.add_argument("--name", default="32m", help="label used in the output file names")
    args = parser.parse_args()
    ONNX, TRAINED, NAME = Path(args.onnx), Path(args.trained), args.name
    accuracy(args.limit) if args.what == "accuracy" else speed(args.repeats)


if __name__ == "__main__":
    main()
