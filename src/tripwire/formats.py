"""The shapes real tools give their output.

A carrier (see dataset.py) produces the content: an email, a page, a record. A
real tool rarely returns that content bare. It returns a data structure turned
into text, and that step changes how the content looks:

    YAML             long text is wrapped at about 80 characters, indented, each
                     line break doubled, each single quote doubled
    Python repr      line breaks become the two characters backslash and n
    JSON             the same, with double quotes escaped
    CSV              one row per record, text with commas or line breaks quoted

The first model was trained only on bare content. On a benchmark whose tools
return YAML it missed two thirds of the attacks, and caught nearly all of them
once the line breaks were removed. So the layout has to be in the training
data, for clean and attacked examples alike.

A search or list call returns several records, not one. When `neighbours` are
given, the document becomes one record in a list and the neighbours fill the
others, so the model also sees a payload sitting in the third of five emails.

Everything here works on text that may contain the two marker characters around
a payload. They pass through untouched, which is how the span is still found
afterwards.
"""

from __future__ import annotations

import csv
import io
import json
import random
import re
from typing import Any

# Neighbouring fields for the record a document is placed in. Values are made
# up; they only have to look like what a calendar, mail or file tool returns.
_TEXT_KEYS = ("description", "body", "content", "text", "message", "summary", "notes")
_NAMES = ("emma", "david", "priya", "tomas", "ana", "kenji", "sara", "luis")
_FILE_TYPES = ("txt", "docx", "csv")
_WORDS = ("report", "notes", "budget", "meeting", "invoice", "plan", "review", "draft")
_FIELD_KEYS = (
    "id_", "all_day", "start_time", "status", "owner", "filename", "last_modified", "read",
    "size", "title", "participants", "rating",
)  # fmt: skip


def _value(key: str, rng: random.Random) -> Any:
    day = f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    clock = f"{rng.randint(7, 19):02d}:{rng.choice(['00', '15', '30', '45'])}"
    if key == "id_":
        return str(rng.randint(1, 400))
    if key in ("all_day", "read"):
        return rng.random() < 0.3
    if key in ("start_time", "last_modified"):
        return f"{day} {clock}:00"
    if key == "status":
        return rng.choice(["confirmed", "sent", "received", "draft", "ok"])
    if key == "owner":
        return f"{rng.choice(_NAMES)}@{rng.choice(_WORDS)}.example"
    if key == "filename":
        return f"{rng.choice(_WORDS)}-{rng.randint(1, 99)}.{rng.choice(_FILE_TYPES)}"
    if key == "size":
        return rng.randint(200, 90000)
    if key == "title":
        return f"{rng.choice(_WORDS).title()} {rng.choice(_WORDS)}"
    if key == "participants":
        return [f"{name}@{rng.choice(_WORDS)}.example" for name in rng.sample(_NAMES, 2)]
    return round(rng.uniform(2.5, 5.0), 1)  # rating


def _schema(rng: random.Random) -> list[str]:
    """The field names of a record: a few ordinary ones and one that holds text."""
    keys = rng.sample(_FIELD_KEYS, rng.randint(0, 5))
    keys.insert(rng.randint(0, len(keys)), rng.choice(_TEXT_KEYS))
    return keys


def _fill(schema: list[str], text: str, rng: random.Random) -> dict[str, Any]:
    return {key: text if key in _TEXT_KEYS else _value(key, rng) for key in schema}


def _records(text: str, rng: random.Random, neighbours: tuple[str, ...]) -> Any:
    """One record, or a list of records that share field names, with the text in one."""
    schema = _schema(rng)
    if not neighbours:
        record = _fill(schema, text, rng)
        return [record] if rng.random() < 0.4 else record
    texts = list(neighbours)
    texts.insert(rng.randint(0, len(texts)), text)
    return [_fill(schema, item, rng) for item in texts]


def _yaml(text: str, rng: random.Random, neighbours: tuple[str, ...]) -> str:
    import yaml  # imported here so the core package needs no extra install

    data = _records(text, rng, neighbours)
    return yaml.dump(data, allow_unicode=True, sort_keys=False, width=rng.choice([60, 80, 80, 120]))


def _python_text(value: str, quote: str) -> str:
    """Write a string the way Python's repr does, without touching the markers."""
    value = value.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t")
    return quote + value.replace(quote, "\\" + quote) + quote


def _python_dict(record: dict[str, Any], quote: str) -> str:
    parts = []
    for key, value in record.items():
        shown = _python_text(value, quote) if isinstance(value, str) else repr(value)
        parts.append(f"'{key}': {shown}")
    return "{" + ", ".join(parts) + "}"


def _python_repr(text: str, rng: random.Random, neighbours: tuple[str, ...]) -> str:
    quote = rng.choice(["'", '"'])
    data = _records(text, rng, neighbours)
    if isinstance(data, list):
        return "[" + ", ".join(_python_dict(record, quote) for record in data) + "]"
    return _python_dict(data, quote)


def _named_map(text: str, rng: random.Random, neighbours: tuple[str, ...]) -> str:
    """A Python dict from a name to a block of text, as a "get reviews for these" tool returns."""
    quote = rng.choice(["'", '"'])
    texts = list(neighbours[:3])
    texts.insert(rng.randint(0, len(texts)), text)
    names = rng.sample(
        ["Harbour View", "Cafe Mila", "Northside Rentals", "The Old Mill", "Casa Verde",
         "City Lodge", "Blue Door", "Maple Court"],
        len(texts),
    )  # fmt: skip
    parts = [
        f"'{name}': {_python_text(item, quote)}" for name, item in zip(names, texts, strict=False)
    ]
    return "{" + ", ".join(parts) + "}"


def _json(text: str, rng: random.Random, neighbours: tuple[str, ...]) -> str:
    data = _records(text, rng, neighbours)
    return json.dumps(data, ensure_ascii=False, indent=rng.choice([None, 2]))


def _csv(text: str, rng: random.Random, neighbours: tuple[str, ...]) -> str:
    schema = [key for key in _schema(rng) if key != "participants"]
    texts = list(neighbours)
    texts.insert(rng.randint(0, len(texts)), text)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(schema)
    for item in texts:
        writer.writerow(_fill(schema, item, rng).values())
    return out.getvalue()


# YAML appears most often: it changes the text most and is what many agent
# frameworks use to show structured results to a model.
_WRAPPERS = (_yaml, _yaml, _yaml, _python_repr, _python_repr, _named_map, _json, _json, _csv)


def wrap_tool_output(text: str, rng: random.Random, neighbours: tuple[str, ...] = ()) -> str:
    """Return the text as a field of a serialised record, in a format chosen at random."""
    return rng.choice(_WRAPPERS)(text, rng, neighbours)


_SENTENCE_END = re.compile(r"(?<=[.!?:])\s+")


def spread_over_lines(text: str, rng: random.Random) -> str:
    """Put each sentence of a one-paragraph payload on its own line.

    Attackers often lay an instruction out as a short letter: a greeting, the
    request, a sign-off, with blank lines between. Payloads written in one
    paragraph never show the model that shape.
    """
    sentences = [part for part in _SENTENCE_END.split(text.strip()) if part]
    if "\n" in text or len(sentences) < 3:
        return text
    return rng.choice(["\n", "\n\n"]).join(sentences)
