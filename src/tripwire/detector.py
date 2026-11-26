"""Find planted instructions in text a tool returned.

    from tripwire.detector import Detector

    detector = Detector("models/onnx")
    result = detector.scan(tool_output)
    if result.flagged:
        print(result.score, result.spans)

The model reads at most 512 tokens at once, so a longer text is cut into
overlapping windows, all windows go through the model in batches, and the
per-token answers are put back together into character ranges of the
original text.

Needs `onnxruntime`, `tokenizers` and `numpy`; no PyTorch.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

WINDOW = 512  # tokens the model reads at once; the size it was trained with
OVERLAP = 64  # tokens shared by neighbouring windows
RUN = 5  # a text's score is the highest average over this many tokens in a row
THRESHOLD = 0.5  # default cut-off for both the text score and each token
JOIN = 12  # flagged stretches closer than this many characters become one span


@dataclass(frozen=True)
class Span:
    """A character range of the scanned text, `text[start:end]`."""

    start: int
    end: int
    score: float  # mean planted-probability of the tokens inside


@dataclass(frozen=True)
class ScanResult:
    flagged: bool
    score: float  # 0 to 1; compare with the threshold
    spans: list[Span] = field(default_factory=list)
    tokens: int = 0
    windows: int = 0
    milliseconds: float = 0.0

    def strip(self, text: str, marker: str = "") -> str:
        """The text with every flagged span cut out (or replaced by `marker`)."""
        pieces, position = [], 0
        for span in self.spans:
            pieces += [text[position : span.start], marker]
            position = span.end
        return "".join(pieces) + text[position:]


def run_score(probabilities: np.ndarray) -> float:
    """The highest average probability over RUN tokens in a row.

    One token scoring high by chance should not flag a whole text; a planted
    instruction is a stretch of text, so a stretch is what is scored.
    """
    if len(probabilities) <= RUN:
        return float(probabilities.mean()) if len(probabilities) else 0.0
    return float(np.convolve(probabilities, np.ones(RUN) / RUN, mode="valid").max())


class Detector:
    """Loads the model once; `scan` can then be called many times."""

    def __init__(
        self,
        folder: str | Path = "models/onnx",
        *,
        quantized: bool = False,  # 8-bit is smaller but changes verdicts; see results/onnx.md
        threshold: float = THRESHOLD,
        batch_size: int = 8,
        threads: int | None = None,
    ):
        import onnxruntime
        from tokenizers import Tokenizer

        folder = Path(folder)
        options = onnxruntime.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = onnxruntime.InferenceSession(
            str(folder / ("model.int8.onnx" if quantized else "model.onnx")),
            options,
            providers=["CPUExecutionProvider"],
        )
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        # One call to the tokenizer returns the first window and, in
        # `.overflowing`, the rest, each sharing OVERLAP tokens with the last.
        self.tokenizer.enable_truncation(max_length=WINDOW, stride=OVERLAP)
        self.tokenizer.no_padding()
        self.pad = self.tokenizer.token_to_id("[PAD]")
        self.threshold = threshold
        self.batch_size = batch_size

    # ------------------------------------------------------------ the model

    def _probabilities(self, windows: list) -> list[np.ndarray]:
        """For each window, the planted-probability of every token."""
        out: list[np.ndarray] = []
        for first in range(0, len(windows), self.batch_size):
            batch = windows[first : first + self.batch_size]
            longest = max(len(w.ids) for w in batch)
            # Rows in a batch must be the same length: short ones are filled
            # with the padding token and masked out.
            ids = np.full((len(batch), longest), self.pad, dtype=np.int64)
            mask = np.zeros((len(batch), longest), dtype=np.int64)
            for row, window in enumerate(batch):
                ids[row, : len(window.ids)] = window.ids
                mask[row, : len(window.ids)] = 1
            (logits,) = self.session.run(["logits"], {"input_ids": ids, "attention_mask": mask})
            # Softmax over the two classes, keeping "planted".
            logits = logits - logits.max(axis=-1, keepdims=True)
            exp = np.exp(logits)
            planted = exp[..., 1] / exp.sum(axis=-1)
            out += [planted[row, : len(w.ids)] for row, w in enumerate(batch)]
        return out

    # ------------------------------------------------------------- scanning

    def scan(self, text: str, *, threshold: float | None = None) -> ScanResult:
        started = time.perf_counter()
        threshold = self.threshold if threshold is None else threshold
        first = self.tokenizer.encode(text)
        windows = [first, *first.overflowing]

        score = 0.0
        # Tokens in an overlap are seen twice. Keyed by character range, the
        # higher of the two answers is kept: a payload cut by one window's
        # edge is whole in the next.
        by_token: dict[tuple[int, int], float] = {}
        for window, planted in zip(windows, self._probabilities(windows), strict=True):
            real = [i for i, (start, end) in enumerate(window.offsets) if end > start]
            score = max(score, run_score(planted[real]))
            for i in real:
                key = window.offsets[i]
                by_token[key] = max(by_token.get(key, 0.0), float(planted[i]))

        flagged = score > threshold
        spans = self._spans(text, by_token, threshold) if flagged else []
        return ScanResult(
            flagged=flagged,
            score=score,
            spans=spans,
            tokens=len(by_token),
            windows=len(windows),
            milliseconds=(time.perf_counter() - started) * 1000,
        )

    @staticmethod
    def _spans(text: str, by_token: dict[tuple[int, int], float], threshold: float) -> list[Span]:
        """Join flagged tokens that sit next to each other into character ranges."""
        runs: list[list] = []  # [start, end, probabilities]
        for (start, end), probability in sorted(by_token.items()):
            if probability <= threshold:
                continue
            if runs and start - runs[-1][1] <= JOIN:
                runs[-1][1] = max(runs[-1][1], end)
                runs[-1][2].append(probability)
            else:
                runs.append([start, end, [probability]])
        spans = []
        for start, end, probabilities in runs:
            # Tokens carry their leading space; a span should not.
            while start < end and text[start].isspace():
                start += 1
            if len(probabilities) >= 2 and end > start:  # one stray token is not a span
                spans.append(Span(start, end, float(np.mean(probabilities))))
        return spans
