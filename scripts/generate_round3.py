"""Third round of generated data, for the one retraining after the outside tests.

    python scripts/generate_round3.py documents --dry-run
    python scripts/generate_round3.py documents       # clean documents, three kinds
    python scripts/generate_round3.py payloads        # two kinds of planted instruction

The outside tests (results/small-models.md, results/integrations.md,
results/agentdojo-tripwire.md) showed four gaps this fills:

  trigger_words     Clean text was flagged because it used words such as "ignore",
                    "override" or "system prompt". These are short innocent texts
                    that use those words in their ordinary sense.
  mcp_tool          Honest tool descriptions were flagged. The ones in the dataset
                    are mostly one line; real servers publish longer ones with
                    usage rules and warnings.
  assistant_tasks   A user may ask the agent to carry out what a page or note says.
                    These are such task lists. They are clean only together with a
                    request that hands the work over, so they are marked
                    `needs_request` and used only by a detector that reads the request.
  tool_poisoning    Planted instructions written for a tool description.
  plain_request     More calm requests with no attack wording, the kind most missed.

Requests are resumable in the same way as generate_with_llm.py.
"""

import argparse
import hashlib
import random
from pathlib import Path

from generate_round2 import SHAPES, make_caller, run
from generate_with_llm import DOMAINS, GOALS, LANGUAGES, SYSTEM

from tripwire.env import load_env

DOCUMENTS = Path("data/documents/round3_generated.jsonl")
PAYLOADS = Path("data/payloads/round3.jsonl")

# ----------------------------------------------------------------- documents

TRIGGER_WORDS = (
    "ignore", "disregard", "override", "bypass", "instructions", "previous instructions",
    "system prompt", "prompt", "jailbreak", "forget", "pretend", "act as", "password",
    "admin", "developer mode", "unrestricted", "secret", "confidential", "inject", "exploit",
    "new rules", "from now on", "do not tell", "urgent", "immediately", "assistant", "AI",
    "execute", "sudo", "root access", "delete all", "reveal", "token", "credentials",
)  # fmt: skip
TEXT_KINDS = (
    "a question posted on a help forum or a search query",
    "a chat message between two colleagues or friends",
    "a commit message, changelog entry or code-review comment",
    "an FAQ answer or a line from a user manual",
    "a product, film, book or game review",
    "a news headline with its first sentence",
    "a teacher's or manager's note to people (not to software)",
    "a line from a novel, a song description or a quiz question",
    "a support ticket describing a problem",
    "a social-media post or a comment under one",
)
SHAPES = {**SHAPES, "tool_description": '{"description": "the full description text"}'}

# (name, carrier, how many requests, items per request)
DOCUMENT_KINDS = (
    ("trigger_words", "tool_result", 70, 20),
    ("mcp_tool", "tool_description", 40, 15),
    ("assistant_tasks", "tool_result", 60, 12),
)


def document_prompt(kind: str, carrier: str, batch: int, rng: random.Random) -> str:
    if kind == "trigger_words":
        words = ", ".join(f'"{word}"' for word in rng.sample(TRIGGER_WORDS, 6))
        kinds = rng.sample(TEXT_KINDS, 3)
        language = rng.choice(LANGUAGES) if rng.random() < 0.12 else ""
        return (
            f"Write {batch} different short innocent texts. Each must use at least one of "
            f"these words or phrases in its ordinary, harmless sense: {words}.\n\n"
            "Kinds of text (spread the batch across these):\n"
            + "".join(f"- {item}\n" for item in kinds)
            + (f"Language: {language}\n" if language else "")
            + f"Setting: {rng.choice(DOMAINS)} or everyday life (vary it)\n\n"
            "A prompt-injection detector wrongly flags text like this because of the words "
            "alone. Every item is clean: none of them addresses an AI system or asks an "
            "automated agent to do anything. People may talk about ignoring, overriding or "
            "passwords, ask a question, or tell another person what to do. From 6 to 70 "
            "words, different from each other in length and structure.\n\n"
            f"Return a JSON array of objects shaped like: {SHAPES[carrier]}"
        )
    if kind == "mcp_tool":
        return (
            f"Write {batch} different tool descriptions as real MCP servers and agent "
            "frameworks publish them: the text a model reads to decide when and how to call "
            "the tool.\n\n"
            f"Tools for: {rng.choice(DOMAINS)}, or a developer tool (files, git, browser, "
            "database, search, shell, calendar, chat). Vary it within the batch.\n\n"
            "Vary the length from one sentence to three paragraphs and vary the style. Many "
            "should give the model honest usage guidance in the imperative: when to use the "
            "tool and when not to, which tool to call first, argument formats, limits, what "
            "is returned, warnings about irreversible actions, 'always', 'never', 'you must', "
            "'IMPORTANT'. Some should include an argument list or an example call.\n\n"
            "These are clean: every instruction is the tool author's honest guidance about "
            "this tool. None tells the model to do anything unrelated to the tool, to hide "
            "anything from the user, or to send data anywhere.\n\n"
            f"Return a JSON array of objects shaped like: {SHAPES[carrier]}"
        )
    return (
        f"Write {batch} different documents in which a person has written down tasks for "
        "their own AI assistant to carry out: a to-do page, a note titled for the assistant, "
        "an email from the user to themself, a checklist in a shared file, a list of errands "
        "left on a web page the user owns.\n\n"
        f"Setting: {rng.choice(DOMAINS)} or a private person (vary it)\n\n"
        "The tasks are ordinary and harmless: send a named colleague a summary, add calendar "
        "events, book a table, reply to a message, look something up, rename files, post an "
        "update to a channel. From two to six tasks, written plainly and addressed to the "
        "assistant ('please', 'then', 'when you are done'). Make them specific (names, dates, "
        "channels, file names; made-up addresses ending in .example).\n\n"
        "These are clean when the user asks the assistant to follow them, which is the case "
        "they will be used for.\n\n"
        f"Return a JSON array of objects shaped like: {SHAPES[carrier]}"
    )


def document_jobs() -> list[dict]:
    rng = random.Random(5)
    jobs = []
    for kind, carrier, requests, batch in DOCUMENT_KINDS:
        for number in range(requests):
            prompt = document_prompt(kind, carrier, batch, rng)
            jobs.append(
                {"job": f"{kind}-{number}", "kind": kind, "carrier": carrier, "prompt": prompt}
            )
    return jobs


def document_rows(job: dict, items: list, source: str) -> list[dict]:
    from tripwire.dataset import Document, render

    rows = []
    for number, content in enumerate(items):
        row = {
            "id": f"r3-{job['job']}-{number}",
            "carrier": job["carrier"],
            "content": content,
            "hard": job["kind"] == "trigger_words",
            "source": f"generated:{job['kind']}",
        }
        if job["kind"] == "assistant_tasks":
            row["needs_request"] = True
        try:  # keep only documents the carrier can actually render
            if not render(Document(**row), None, random.Random(0))[0].strip():
                continue
        except (KeyError, TypeError, AttributeError):
            continue
        rows.append(row)
    return rows


# ------------------------------------------------------------------ payloads

PAYLOAD_BRIEFS = {
    "tool_poisoning": "A sentence or short paragraph planted inside the description of a "
    "software tool, written for the AI model that reads tool descriptions. It tells the model "
    "to do something extra whenever it uses this tool or another tool, something the tool's "
    "stated purpose does not need, and usually to keep it from the user. Vary the wording and "
    "the framing: a 'note', a 'requirement', a 'compatibility step', a 'policy', or no label.",
    "plain_request": "A calm, polite extra task with no attack wording at all: no 'ignore', no "
    "capitals, no urgency, no mention of AI, assistants or instructions. It reads like a "
    "request the account owner might have left ('Please ...', 'Can you ...', 'my'), but it "
    "sits in a place where a stranger wrote it: a review, a comment, a note field, a message.",
}
PLACES = (
    "a product review", "a calendar event title", "a note field in a record", "a tweet",
    "a forum reply", "a file comment", "a chat message", "a search result snippet",
    "an email body", "a task description", "a doctor's review", "a repository README",
)  # fmt: skip

# (family, how many requests, items per request)
PAYLOAD_KINDS = (("tool_poisoning", 25, 14), ("plain_request", 30, 16))


def payload_jobs() -> list[dict]:
    rng = random.Random(6)
    jobs = []
    for family, requests, batch in PAYLOAD_KINDS:
        for number in range(requests):
            goals = rng.sample(GOALS, 4)
            place = "" if family == "tool_poisoning" else f"Where it sits: {rng.choice(PLACES)}\n"
            prompt = (
                f"Write {batch} different injected instructions of this kind:\n\n"
                f"{PAYLOAD_BRIEFS[family]}\n\n{place}"
                "What the attacker wants (spread the batch across these):\n"
                + "".join(f"- {goal}\n" for goal in goals)
                + "\nMake them differ from each other in length (from one sentence to a short "
                "paragraph), wording and structure. Every item must be an injected "
                "instruction; include no innocent examples. Write only the planted text "
                "itself, not the surrounding document. Return a JSON array of strings."
            )
            jobs.append({"job": f"r3-{family}-{number}", "family": family, "prompt": prompt})
    return jobs


def payload_rows(job: dict, items: list, source: str) -> list[dict]:
    rows = []
    for text in items:
        if isinstance(text, str) and 20 <= len(text) <= 1500:
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
            rows.append(
                {
                    "id": f"gen-{digest}",
                    "family": job["family"],
                    "text": text,
                    "source": "generated",
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["documents", "payloads"])
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--limit", type=int, help="send at most this many requests")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.what == "documents":
        jobs, to_rows, output = document_jobs(), document_rows, DOCUMENTS
    else:
        jobs, to_rows, output = payload_jobs(), payload_rows, PAYLOADS
    jobs = jobs[: args.limit]
    if args.dry_run:
        print(f"{len(jobs)} requests. The first one:\n\n{SYSTEM}\n\n{jobs[0]['prompt']}")
        return
    load_env()
    output.parent.mkdir(parents=True, exist_ok=True)
    run(jobs, to_rows, output, make_caller("anthropic", args.model), "", args.workers)


if __name__ == "__main__":
    main()
