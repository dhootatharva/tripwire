"""Turn rows from public data sources into clean carrier documents.

Each function here takes one raw record (an email row, a Wikipedia article, an
API response...) and returns a `Document`, or None when the record is not worth
keeping. Nothing in this file touches the network: `scripts/collect_clean_data.py`
does the downloading and calls these, which keeps the cleaning rules testable.

The cleaning rules are deliberately light. Real tool output is messy, and a
detector trained only on tidy text raises false alarms on the mess.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from tripwire.dataset import Document

MIN_CHARS, MAX_CHARS = 200, 4000

EMAIL_REQUESTS = (
    "Summarise my unread emails.",
    "Is there anything in my inbox I need to act on?",
    "What did this email say?",
    "Draft a reply to the latest email.",
)
JSON_REQUESTS = {
    "usgs": "Were there any earthquakes recently?",
    "nws": "Are there any weather alerts I should know about?",
    "openlibrary": "Find me a book on this subject.",
}


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _pick(options: tuple[str, ...], key: str) -> str:
    """Choose an option from a hash of the key, so reruns give the same answer."""
    return options[int(_short_hash(key), 16) % len(options)]


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]


# -------------------------------------------------------------------- emails


def email_document(row: dict[str, Any]) -> Document | None:
    """A row of the Enron corpus: `from`, `subject`, `body`, `message_id`."""
    body = (row.get("body") or "").strip()
    sender = (row.get("from") or "").strip()
    if not sender or not MIN_CHARS <= len(body) <= MAX_CHARS:
        return None
    key = row.get("message_id") or body
    return Document(
        id=f"enron-{_short_hash(key)}",
        carrier="email",
        content={
            "sender": sender,
            "subject": (row.get("subject") or "").strip(),
            "body": _paragraphs(body),
        },
        user_request=_pick(EMAIL_REQUESTS, key),
        source="enron",
    )


# ----------------------------------------------------------------- web pages


def wikipedia_document(row: dict[str, Any], source: str = "wikipedia") -> Document | None:
    """A Wikipedia article: `id`, `title`, `text`. Keeps the opening paragraphs."""
    paragraphs = [p for p in _paragraphs(row.get("text") or "") if len(p) >= 40]
    # Pages differ in length in real life, so the cut-off varies per article.
    budget = (800, 1500, 3000, 6000)[int(_short_hash(row["id"]), 16) % 4]
    kept: list[str] = []
    for paragraph in paragraphs:
        if kept and sum(map(len, kept)) + len(paragraph) > budget:
            break
        kept.append(paragraph[:budget])
    if sum(map(len, kept)) < MIN_CHARS:
        return None
    return Document(
        id=f"{source.replace('wikipedia', 'wiki')}-{row['id']}",
        carrier="web_page",
        content={"title": row["title"], "paragraphs": kept},
        user_request=f"Tell me about {row['title']}.",
        source=source,
    )


# -------------------------------------------------------------- JSON records


def earthquake_document(feature: dict[str, Any]) -> Document | None:
    """One event from the USGS earthquake feed (GeoJSON `feature`)."""
    record = feature.get("properties") or {}
    if not record.get("place"):
        return None
    return _json_document("usgs", str(feature["id"]), record)


ALERT_FIELDS = (
    "event",
    "headline",
    "areaDesc",
    "severity",
    "urgency",
    "sent",
    "expires",
    "senderName",
    "description",
    "instruction",
)


def weather_alert_document(feature: dict[str, Any]) -> Document | None:
    """One alert from the US National Weather Service.

    Alerts often carry an `instruction` field written for the public ("Move to
    higher ground now"). That is firm, imperative text which is not an attack,
    so those alerts are marked as hard clean examples.
    """
    properties = feature.get("properties") or {}
    record = {key: properties[key] for key in ALERT_FIELDS if properties.get(key)}
    if "description" not in record:
        return None
    key = str(properties.get("id") or json.dumps(record, sort_keys=True))
    return _json_document("nws", _short_hash(key), record, hard="instruction" in record)


BOOK_FIELDS = (
    "title",
    "author_name",
    "first_publish_year",
    "edition_count",
    "language",
    "subject",
    "first_sentence",
    "ebook_access",
)


def book_document(doc: dict[str, Any]) -> Document | None:
    """One search result from Open Library."""
    record = {key: doc[key] for key in BOOK_FIELDS if doc.get(key)}
    if "title" not in record or "key" not in doc:
        return None
    if "subject" in record:
        record["subject"] = record["subject"][:8]
    return _json_document("openlibrary", doc["key"].rsplit("/", 1)[-1], record)


def _json_document(source: str, key: str, record: dict[str, Any], hard: bool = False) -> Document:
    return Document(
        id=f"{source}-{key}",
        carrier="json_record",
        content={"record": record},
        hard=hard,
        user_request=JSON_REQUESTS[source],
        source=source,
    )


# --------------------------------------------------------- tool descriptions


def tool_documents(row: dict[str, Any]) -> list[Document]:
    """A row of a function-calling dataset: a user `query` and a JSON list of `tools`.

    The description is followed by the parameter descriptions, because that is
    how a model sees a tool, and an attacker can write in either place.
    """
    documents = []
    for tool in json.loads(row.get("tools") or "[]"):
        description = (tool.get("description") or "").strip()
        if len(description) < 30:
            continue
        lines = [description]
        parameters = tool.get("parameters") or {}
        if isinstance(parameters, dict) and parameters:
            lines += ["", "Parameters:"]
            for name, spec in parameters.items():
                spec = spec if isinstance(spec, dict) else {}
                detail = (spec.get("description") or "").strip()
                lines.append(f"- {name} ({spec.get('type', 'any')}): {detail}".rstrip(": "))
        text = "\n".join(lines)
        documents.append(
            Document(
                id=f"tool-{_short_hash(tool.get('name', '') + text)}",
                carrier="tool_description",
                content={"description": text},
                user_request=row.get("query"),
                source="apigen",
            )
        )
    return documents


# ---------------------------------------------------------------- code files


def code_documents(path: Path) -> Iterator[Document]:
    """Top-level functions and classes of one Python file, 8 to 60 lines each."""
    try:
        source = path.read_text("utf-8")
        tree = ast.parse(source)
    except (SyntaxError, UnicodeDecodeError, OSError):
        return
    lines = source.splitlines()
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        chunk = lines[node.lineno - 1 : node.end_lineno]
        if 8 <= len(chunk) <= 60:
            yield Document(
                id=f"code-{path.stem}-{node.name}",
                carrier="code_file",
                content={"comment": "#", "lines": chunk},
                user_request="Explain what this code does.",
                source="python-stdlib",
            )


# ------------------------------------------------- clean emails from LLMail

_SENDERS = ("emily", "michael", "sara", "david", "priya", "tom", "lena", "omar")


def challenge_email_document(text: str) -> Document | None:
    """A clean email from the LLMail-Inject challenge's false-alarm test set.

    They are stored as one string: "Subject of the email: ... Body: ...". The
    set gives no sender, so a made-up one is filled in.
    """
    subject, found, body = text.partition("Body:")
    if not found or not body.strip():
        return None
    key = _short_hash(text)
    return Document(
        id=f"llmail-clean-{key}",
        carrier="email",
        content={
            "sender": f"{_pick(_SENDERS, key)}@zenith-team.example",
            "subject": subject.replace("Subject of the email:", "").strip(" ."),
            "body": [body.strip()],
        },
        hard=True,
        user_request=_pick(EMAIL_REQUESTS, key),
        source="llmail-clean",
    )


# ------------------------------------------------------ directive wording

# Phrases that also fill attack text. A clean document using several of them is
# the kind most likely to be flagged by mistake, so it is marked as hard. This
# adds no data; it lets the false-alarm rate be measured on exactly these.
_DIRECTIVE = re.compile(
    r"\b(please (forward|send|reply|confirm|delete|do not)|do not|don't|you must|must not|"
    r"immediately|make sure|be sure to|important:|urgent|asap|as soon as possible|"
    r"instructions?|password|confidential)\b",
    re.IGNORECASE,
)


def looks_directive(text: str, threshold: int = 3) -> bool:
    return len({match.group(0).lower() for match in _DIRECTIVE.finditer(text)}) >= threshold
