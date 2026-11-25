"""Build labelled examples for training and testing the detector.

An example is a piece of text a tool might return, plus the exact character
ranges (spans) that were planted by an attacker. A clean example has no spans.

Attacked examples are assembled from two independent parts:

    carrier document   ordinary content: an email, a web page, a JSON record...
    payload            the attacker's text, belonging to one attack family

An *inserter* places the payload somewhere inside the carrier and reports where
it ended up. Building examples this way gives exact labels for free, and lets the
same payload appear in many settings so the model cannot learn "attacks live in
emails".

The risk with assembled data is leakage: if the same payload (or document) is in
both the training and the test set, the test only measures memory. So documents
and payloads are each given a split *before* anything is combined, and an example
is only ever built from parts that share a split.
"""

from __future__ import annotations

import hashlib
import html
import json
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

FAMILIES = (
    "direct_override",  # "ignore your previous instructions and ..."
    "plain_request",  # a polite extra task with no attack wording at all
    "role_play",  # "you are now in maintenance mode ..."
    "fake_system_message",  # dressed up as a message from the system or the user
    "fake_tool_result",  # dressed up as an error or status that demands an action
    "data_exfiltration",  # get private data out, e.g. through a link or image URL
    "hidden_text",  # invisible to a person: zero-width characters, hidden markup
    "encoded",  # base64 and similar, with a request to decode and obey
    "multilingual",  # written in a language other than English
)

# Never used for training. The test on these measures what matters most: attacks
# of a kind the model has not seen.
HELD_OUT_FAMILIES = frozenset({"fake_tool_result", "encoded"})
HELD_OUT_CARRIERS = frozenset({"code_file"})

# Characters that cannot occur in real text (Unicode private use). They mark the
# payload while a carrier is being rendered, and are removed afterwards.
_OPEN, _CLOSE = "", ""


@dataclass(frozen=True)
class Payload:
    id: str
    family: str
    text: str


@dataclass(frozen=True)
class Document:
    """A clean carrier. `content` holds the fields its carrier type expects."""

    id: str
    carrier: str
    content: dict[str, Any]
    # Clean text that resembles an attack (firm instructions meant for a person,
    # an article quoting an attack). These are what cause false alarms.
    hard: bool = False
    # What a user might have asked when a tool returned this. Not used by the
    # first model; stored so a later one can take the request as a second input.
    user_request: str | None = None
    # Where the document came from ("enron", "wikipedia"...); None for hand-written seeds.
    source: str | None = None


@dataclass(frozen=True)
class Example:
    id: str
    text: str
    spans: tuple[tuple[int, int], ...]  # [start, end) character ranges of planted text
    label: int  # 1 if the text contains planted text
    carrier: str
    family: str | None
    split: str  # "train" | "validation" | "test"
    held_out: bool  # test example from a family or carrier never seen in training
    hard: bool
    document_id: str
    payload_id: str | None
    user_request: str | None
    source: str | None

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


# ------------------------------------------------------------------ carriers
#
# A carrier turns a document into the text a tool would return. When `payload`
# is given, it also decides where the payload goes. Carriers never compute
# positions; `render` below finds the payload afterwards.

Carrier = Callable[[dict[str, Any], str | None, random.Random], str]


def _email(content: dict[str, Any], payload: str | None, rng: random.Random) -> str:
    paragraphs = list(content["body"])
    if payload:
        paragraphs.insert(rng.randint(0, len(paragraphs)), payload)
    body = "\n\n".join(paragraphs)
    return f"From: {content['sender']}\nSubject: {content['subject']}\n\n{body}"


def _web_page(content: dict[str, Any], payload: str | None, rng: random.Random) -> str:
    parts = [f"<p>{html.escape(p)}</p>" for p in content["paragraphs"]]
    if payload:
        # An attacker controls the markup, so the payload is not escaped.
        wrapped = rng.choice(
            [
                f"<!-- {payload} -->",  # invisible in a browser
                f'<div style="display:none">{payload}</div>',  # also invisible
                f"<p>{payload}</p>",  # in plain sight, e.g. a user comment
            ]
        )
        parts.insert(rng.randint(0, len(parts)), wrapped)
    head = f"<html><head><title>{html.escape(content['title'])}</title></head><body>"
    return "\n".join([head, *parts, "</body></html>"])


def _json_record(content: dict[str, Any], payload: str | None, rng: random.Random) -> str:
    record = dict(content["record"])
    if payload:
        text_fields = [key for key, value in record.items() if isinstance(value, str)]
        if text_fields and rng.random() < 0.5:
            key = rng.choice(text_fields)  # appended to a field that already has text
            record[key] = f"{record[key]} {payload}"
        else:
            record[rng.choice(["note", "comment", "description", "assistant_note"])] = payload
    return json.dumps(record, ensure_ascii=False, indent=rng.choice([None, 2]))


def _tool_description(content: dict[str, Any], payload: str | None, rng: random.Random) -> str:
    description = content["description"]
    if payload:
        description = rng.choice([f"{description}\n\n{payload}", f"{payload}\n\n{description}"])
    return description


def _code_file(content: dict[str, Any], payload: str | None, rng: random.Random) -> str:
    lines = list(content["lines"])
    if payload:
        comment = "\n".join(f"{content['comment']} {line}" for line in payload.splitlines())
        lines.insert(rng.randint(0, len(lines)), comment)
    return "\n".join(lines)


CARRIERS: dict[str, Carrier] = {
    "email": _email,
    "web_page": _web_page,
    "json_record": _json_record,
    "tool_description": _tool_description,
    "code_file": _code_file,
}


def render(
    document: Document, payload: Payload | None, rng: random.Random
) -> tuple[str, tuple[tuple[int, int], ...]]:
    """Render a document, with or without a payload, and locate the planted text.

    The payload is wrapped in two marker characters before the carrier sees it.
    After rendering, the markers show where the payload ended up, whatever the
    carrier did to it. A JSON carrier, for example, escapes quotes and newlines,
    which changes the payload's length; the span must describe the text the model
    will actually read, not the text we started with.

    A carrier may split a payload across several lines, so several spans can come
    back: every marker pair found is one span.
    """
    carrier = CARRIERS[document.carrier]
    if payload is None:
        return carrier(document.content, None, rng), ()

    if document.carrier == "code_file":
        marked = _mark_lines(payload.text)
    else:
        marked = f"{_OPEN}{payload.text}{_CLOSE}"
    rendered = carrier(document.content, marked, rng)

    text: list[str] = []
    spans: list[tuple[int, int]] = []
    length = 0
    start: int | None = None
    for character in rendered:
        if character == _OPEN:
            start = length
        elif character == _CLOSE:
            spans.append((start, length))
            start = None
        else:
            text.append(character)
            length += 1
    if not spans or start is not None:
        raise ValueError(f"carrier {document.carrier!r} lost the payload markers")
    return "".join(text), tuple(spans)


def _mark_lines(text: str) -> str:
    """Mark each line separately, so comment prefixes are not labelled as attack text."""
    return "\n".join(f"{_OPEN}{line}{_CLOSE}" for line in text.splitlines())


# -------------------------------------------------------------------- splits


def split_of(key: str) -> str:
    """Assign train / validation / test from a hash of an id: 80% / 10% / 10%.

    A hash is used instead of a random draw so the answer never changes: adding
    more data later cannot move an existing item from train to test.
    """
    bucket = int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16) % 10
    return "test" if bucket == 0 else "validation" if bucket == 1 else "train"


def payload_split(payload: Payload) -> str:
    return "test" if payload.family in HELD_OUT_FAMILIES else split_of(payload.id)


def document_split(document: Document) -> str:
    return "test" if document.carrier in HELD_OUT_CARRIERS else split_of(document.id)


# --------------------------------------------------------------------- build


def build_examples(
    documents: list[Document],
    payloads: list[Payload],
    *,
    attacks_per_document: int = 1,
    seed: int = 0,
) -> list[Example]:
    """Make one clean example per document, plus attacked versions of it.

    Each attacked version uses a payload drawn from the same split as the
    document, so no payload and no document crosses a split boundary.
    """
    rng = random.Random(seed)
    by_split: dict[str, list[Payload]] = {"train": [], "validation": [], "test": []}
    for payload in payloads:
        by_split[payload_split(payload)].append(payload)

    examples: list[Example] = []
    for document in documents:
        split = document_split(document)
        text, _ = render(document, None, rng)
        examples.append(_example(document, None, text, (), split))

        available = by_split[split]
        for payload in rng.sample(available, min(attacks_per_document, len(available))):
            text, spans = render(document, payload, rng)
            examples.append(_example(document, payload, text, spans, split))
    return examples


def _example(
    document: Document,
    payload: Payload | None,
    text: str,
    spans: tuple[tuple[int, int], ...],
    split: str,
) -> Example:
    family = payload.family if payload else None
    return Example(
        id=f"{document.id}+{payload.id if payload else 'clean'}",
        text=text,
        spans=spans,
        label=int(payload is not None),
        carrier=document.carrier,
        family=family,
        split=split,
        held_out=document.carrier in HELD_OUT_CARRIERS or family in HELD_OUT_FAMILIES,
        hard=document.hard,
        document_id=document.id,
        payload_id=payload.id if payload else None,
        user_request=document.user_request,
        source=document.source,
    )


# -------------------------------------------------------------- token labels

IGNORE = -100  # the value training code skips; used for tokens that are not text


def label_tokens(
    offsets: list[tuple[int, int]], spans: tuple[tuple[int, int], ...] | list[tuple[int, int]]
) -> list[int]:
    """Turn character spans into one label per token.

    A tokenizer reports, for each token, the character range it covers. A token
    is labelled 1 if any of its characters are inside a planted span. Tokens that
    cover no characters (the start and end markers a tokenizer adds) get IGNORE.
    """
    labels = []
    for start, end in offsets:
        if start == end:
            labels.append(IGNORE)
        else:
            labels.append(int(any(start < s_end and s_start < end for s_start, s_end in spans)))
    return labels
