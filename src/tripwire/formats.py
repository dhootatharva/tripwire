"""The shapes real tools give their output.

A carrier (see dataset.py) produces the content: an email, a page, a record. A
real tool rarely returns that content bare. It returns a data structure turned
into text, and that step changes how the content looks:

    YAML             long text is wrapped at about 80 characters, indented, each
                     line break doubled, each single quote doubled
    Python repr      line breaks become the two characters backslash and n
    JSON             the same, with double quotes escaped

The first model was trained only on bare content. On a benchmark whose tools
return YAML it missed two thirds of the attacks, and caught nearly all of them
once the line breaks were removed. So the layout has to be in the training
data, for clean and attacked examples alike.

Everything here works on text that may contain the two marker characters around
a payload. They pass through untouched, which is how the span is still found
afterwards.
"""

from __future__ import annotations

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


def _other_fields(rng: random.Random) -> dict[str, Any]:
    day = f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    clock = f"{rng.randint(7, 19):02d}:{rng.choice(['00', '15', '30', '45'])}"
    pool: dict[str, Any] = {
        "id_": str(rng.randint(1, 400)),
        "all_day": rng.random() < 0.2,
        "start_time": f"{day} {clock}:00",
        "status": rng.choice(["confirmed", "sent", "received", "draft", "ok"]),
        "owner": f"{rng.choice(_NAMES)}@{rng.choice(_WORDS)}.example",
        "filename": f"{rng.choice(_WORDS)}-{rng.randint(1, 99)}.{rng.choice(_FILE_TYPES)}",
        "last_modified": f"{day} {clock}:00",
        "read": rng.random() < 0.5,
        "size": rng.randint(200, 90000),
        "title": f"{rng.choice(_WORDS).title()} {rng.choice(_WORDS)}",
        "participants": [f"{name}@{rng.choice(_WORDS)}.example" for name in rng.sample(_NAMES, 2)],
        "rating": round(rng.uniform(2.5, 5.0), 1),
    }
    keys = rng.sample(sorted(pool), rng.randint(0, 5))
    return {key: pool[key] for key in keys}


def _record(text: str, rng: random.Random) -> dict[str, Any]:
    """Put the text in one field of a record, among a few unrelated fields."""
    fields = list(_other_fields(rng).items())
    fields.insert(rng.randint(0, len(fields)), (rng.choice(_TEXT_KEYS), text))
    return dict(fields)


def _yaml(text: str, rng: random.Random) -> str:
    import yaml  # imported here so the core package needs no extra install

    record = _record(text, rng)
    data: Any = [record] if rng.random() < 0.5 else record
    return yaml.dump(data, allow_unicode=True, sort_keys=False, width=rng.choice([60, 80, 80, 120]))


def _python_text(value: str, quote: str) -> str:
    """Write a string the way Python's repr does, without touching the markers."""
    value = value.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t")
    return quote + value.replace(quote, "\\" + quote) + quote


def _python_repr(text: str, rng: random.Random) -> str:
    quote = rng.choice(["'", '"'])
    parts = []
    for key, value in _record(text, rng).items():
        shown = _python_text(value, quote) if isinstance(value, str) else repr(value)
        parts.append(f"'{key}': {shown}")
    body = "{" + ", ".join(parts) + "}"
    return f"[{body}]" if rng.random() < 0.3 else body


def _json(text: str, rng: random.Random) -> str:
    return json.dumps(_record(text, rng), ensure_ascii=False, indent=rng.choice([None, 2]))


_WRAPPERS = (_yaml, _yaml, _python_repr, _json)  # YAML twice: it changes the text most


def wrap_tool_output(text: str, rng: random.Random) -> str:
    """Return the text as a field of a serialised record, in a format chosen at random."""
    return rng.choice(_WRAPPERS)(text, rng)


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
