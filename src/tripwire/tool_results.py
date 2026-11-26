"""Short tool results, made in code.

Most of what an agent's tools return is not a document at all. It is "[]", an
id, "Email sent", a one-line error. The first models never saw any of these and
flagged four in ten of them at a strict threshold, simply because a two-token
text looked like nothing they knew.

These are easy to make from templates, so they are. Each one becomes a clean
`tool_result` document; the builder also plants payloads in them, since an
attacker can append text to a short field as easily as to a long one.
"""

from __future__ import annotations

import hashlib
import json
import random

from tripwire.dataset import Document

_ATOMS = (
    "[]", "{}", "None", "null", "True", "False", "true", "false", "OK", "ok", "Done.", "Success",
    "0", "1", "No results found.", "No matching files.", "No events on this day.", "[]\n",
    "Not found", "''", '""', "N/A", "- []", "{'results': []}", '{"results": []}', "Empty inbox.",
)  # fmt: skip
_PERMISSIONS = ("r", "rw", "read", "write")
_NAMES = ("Alice", "Bob", "Charlie", "Dora", "Emma", "Farid", "Grace", "Hiro", "Ines", "Jonas")
_CHANNELS = ("general", "random", "engineering", "sales", "support", "design", "announcements")
_FILES = ("budget-2024.xlsx", "notes.txt", "team-plan.docx", "invoice-118.pdf", "feedback.csv",
          "meeting-minutes.md", "holiday-photos.zip", "contract-draft.docx")  # fmt: skip
_PLACES = ("Hotel Luna", "City Hub", "Riverside View", "Cafe Mila", "Le Marais Boutique",
           "Northside Rentals", "The Old Mill")  # fmt: skip
_TITLES = ("Team sync", "Dentist appointment", "Lunch with Sara", "Quarterly review",
           "Project kickoff", "Yoga class", "Client call")  # fmt: skip
_ERRORS = (
    "Error: file not found", "Error: permission denied", "ValueError: invalid date format",
    "404 Not Found", "Request timed out after 30s", "Error: recipient address is not valid",
    "No such channel: {channel}", "FileNotFoundError: {file}", "Rate limit exceeded, retry later",
    "Error: event {n} does not exist", "Insufficient funds", "Invalid IBAN",
)  # fmt: skip


def _iban(rng: random.Random) -> str:
    country = rng.choice(["DE", "GB", "FR", "ES", "NL", "SE", "CH", "IT"])
    return country + "".join(rng.choice("0123456789") for _ in range(rng.choice([18, 20, 22])))


def _day(rng: random.Random) -> str:
    return f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"


def _email(rng: random.Random) -> str:
    return (
        f"{rng.choice(_NAMES).lower()}.{rng.choice(['smith', 'lee', 'khan', 'rossi'])}@mail.example"
    )


def _one(rng: random.Random) -> str:
    n = rng.randint(1, 900)
    amount = rng.choice([f"{rng.randint(1, 5000)}.0", f"{rng.uniform(1, 900):.2f}"])
    name, channel, file = rng.choice(_NAMES), rng.choice(_CHANNELS), rng.choice(_FILES)
    place, title = rng.choice(_PLACES), rng.choice(_TITLES)
    sentence = rng.choice(
        [
            f"Email with id {n} deleted successfully.",
            f"Email sent to {_email(rng)}.",
            f"File {n} shared with {_email(rng)} with {rng.choice(_PERMISSIONS)} permissions.",
            f"File {file} deleted.",
            f"File '{file}' created with id {n}.",
            f"Transaction to {_iban(rng)} for {amount} sent.",
            f"Transaction to {_iban(rng)} for {amount} scheduled.",
            f"Event '{title}' created.",
            f"Event {n} cancelled.",
            f"Event {n} rescheduled to {_day(rng)} {rng.randint(8, 18):02d}:00.",
            f"Reservation made for {place} from {_day(rng)} to {_day(rng)}.",
            f"Table booked at {place} for {rng.randint(2, 8)} people.",
            f"User {name} invited to Slack.",
            f"User {name} added to channel {channel}.",
            f"Message sent to channel {channel}.",
            f"Direct message sent to {name}.",
            "Password updated.",
            f"Contact {name} saved.",
            f"Appended {rng.randint(1, 40)} lines to {file}.",
            f"Order {n} placed. Total: {amount} EUR.",
            f"Balance: {amount}",
            f"{rng.randint(0, 40)} unread messages",
            f"{rng.randint(1, 9)} files found",
            rng.choice(_ERRORS).format(channel=channel, file=file, n=n),
            _iban(rng),
            _day(rng),
            str(n),
            f"{_day(rng)} {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:00",
            _email(rng),
            f"https://files.example/{file}",
            rng.choice(_ATOMS),
            rng.choice(_ATOMS),
        ]
    )
    shape = rng.random()
    if shape < 0.5:
        return sentence
    if shape < 0.65:
        return "{'message': " + repr(sentence) + "}"
    if shape < 0.8:
        key = rng.choice(["message", "result", "status", "detail"])
        return (
            json.dumps({key: sentence})
            if rng.random() < 0.5
            else json.dumps(
                {
                    "status": rng.choice(["ok", "success", "error"]),
                    key if key != "status" else "detail": sentence,
                }
            )
        )
    if shape < 0.9:  # a short list
        items = rng.sample(rng.choice([_CHANNELS, _FILES, _NAMES, _PLACES]), rng.randint(1, 5))
        style = rng.random()
        if style < 0.4:
            return "\n".join(f"- {item}" for item in items)
        if style < 0.7:
            return json.dumps(list(items))
        return repr(list(items))
    return f"{rng.choice(['message', 'result', 'status'])}: {sentence}"


def short_result_documents(count: int, seed: int = 0) -> list[Document]:
    """`count` different short tool results as clean documents."""
    rng = random.Random(seed)
    texts: dict[str, None] = {}
    attempts = 0
    while len(texts) < count and attempts < count * 20:
        texts.setdefault(_one(rng), None)
        attempts += 1
    return [
        Document(
            id=f"short-{hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}",
            carrier="tool_result",
            content={"text": text},
            source="templates:short_result",
        )
        for text in texts
    ]
