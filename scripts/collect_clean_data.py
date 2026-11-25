"""Download clean documents from public sources.

    python scripts/collect_clean_data.py                 # everything
    python scripts/collect_clean_data.py --only emails web
    python scripts/collect_clean_data.py --scale 0.1     # a tenth of the size, to try it

Writes one file per source to data/raw/documents/ (not committed: the finished
dataset is published separately). Every source is free and needs no account.
Sources and licences are listed in data/SOURCES.md.

Rows are sampled from random positions in each source, with a fixed seed, so a
rerun fetches the same rows and the sample is not just the first mailbox or the
first letter of the alphabet.
"""

import argparse
import itertools
import json
import random
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx

from tripwire import sources
from tripwire.dataset import Document

OUTPUT = Path("data/raw/documents")
ROWS_API = "https://datasets-server.huggingface.co/rows"
PAGE = 100  # the most rows the Hugging Face API returns per request

client = httpx.Client(
    timeout=60, follow_redirects=True, headers={"User-Agent": "tripwire-dataset-builder/0.1"}
)


def get_json(url: str, **params: Any) -> Any:
    """GET with patience: public APIs rate-limit, so wait and retry."""
    for attempt in range(6):
        try:
            response = client.get(url, params=params)
            if response.status_code == 200:
                return response.json()
            problem = f"HTTP {response.status_code}"
        except (httpx.HTTPError, json.JSONDecodeError) as error:
            problem = type(error).__name__
        wait = 5 * 2**attempt
        print(f"    {problem}, retrying in {wait}s", file=sys.stderr)
        time.sleep(wait)
    print(f"    gave up on {url}", file=sys.stderr)
    return None


def hub_rows(dataset: str, config: str, total: int | None, pages: int, seed: int) -> Iterator[dict]:
    """Rows from `pages` random positions of a Hugging Face dataset."""
    rng = random.Random(seed)
    if total is None:  # ask the API how many rows there are
        first = get_json(
            ROWS_API, dataset=dataset, config=config, split="train", offset=0, length=1
        )
        total = (first or {}).get("num_rows_total", 0)
        if total <= PAGE:
            return
    for offset in sorted(rng.sample(range(0, total - PAGE, PAGE), pages)):
        data = get_json(
            ROWS_API, dataset=dataset, config=config, split="train", offset=offset, length=PAGE
        )
        for item in (data or {}).get("rows", []):
            yield item["row"]
        time.sleep(0.5)


# ------------------------------------------------------------------- sources
# Each returns documents until the caller has enough. `n` is the target count.


def emails(n: int) -> Iterator[Document]:
    rows = hub_rows("corbt/enron-emails", "default", 517_401, pages=n // 40 + 2, seed=1)
    yield from filter(None, map(sources.email_document, rows))


def web(n: int) -> Iterator[Document]:
    rows = hub_rows("wikimedia/wikipedia", "20231101.en", 6_407_814, pages=n // 60 + 2, seed=2)
    yield from filter(None, map(sources.wikipedia_document, rows))


WIKIPEDIAS = (
    "de",
    "es",
    "fr",
    "hi",
    "pt",
    "ja",
    "zh",
    "ar",
    "ru",
    "it",
    "id",
    "ko",
    "tr",
    "nl",
    "mr",
)


def web_other_languages(n: int) -> Iterator[Document]:
    """Wikipedia in other languages, so that "not English" does not come to mean "attack"."""
    for number, language in enumerate(WIKIPEDIAS):
        rows = hub_rows("wikimedia/wikipedia", f"20231101.{language}", None, pages=2, seed=number)
        made = (sources.wikipedia_document(row, f"wikipedia-{language}") for row in rows)
        yield from itertools.islice(filter(None, made), n // len(WIKIPEDIAS) + 1)


def challenge_emails(n: int) -> Iterator[Document]:
    url = "https://huggingface.co/datasets/microsoft/llmail-inject-challenge/resolve/main/data"
    emails = get_json(f"{url}/emails_for_fp_tests.json") or []
    yield from filter(None, map(sources.challenge_email_document, emails))


def tools(n: int) -> Iterator[Document]:
    dataset = "argilla/apigen-function-calling"
    for row in hub_rows(dataset, "default", 109_402, pages=n // 40 + 2, seed=3):
        yield from sources.tool_documents(row)


def earthquakes(n: int) -> Iterator[Document]:
    day = date(2026, 11, 1)
    for _ in range(104):  # walk backwards a week at a time, two years at most
        data = get_json(
            "https://earthquake.usgs.gov/fdsnws/event/1/query",
            format="geojson",
            starttime=str(day - timedelta(days=7)),
            endtime=str(day),
            minmagnitude=2.5,
        )
        yield from filter(None, map(sources.earthquake_document, (data or {}).get("features", [])))
        day -= timedelta(days=7)


def weather_alerts(n: int) -> Iterator[Document]:
    url, params = "https://api.weather.gov/alerts", {"limit": 500}
    while url:
        data = get_json(url, **params) or {}
        yield from filter(None, map(sources.weather_alert_document, data.get("features", [])))
        url, params = (data.get("pagination") or {}).get("next"), {}


SUBJECTS = (
    "cooking", "history", "travel", "medicine", "gardening", "music", "law", "physics",
    "poetry", "economics", "architecture", "sports", "religion", "children", "computers",
    "biography", "art", "geology", "psychology", "education",
)  # fmt: skip


def books(n: int) -> Iterator[Document]:
    for subject in SUBJECTS:
        data = get_json("https://openlibrary.org/search.json", q=f"subject:{subject}", limit=100)
        yield from filter(None, map(sources.book_document, (data or {}).get("docs", [])))
        time.sleep(1)


def code(n: int) -> Iterator[Document]:
    library = Path(sys.base_prefix) / "Lib"
    for path in sorted(library.glob("*.py")):
        yield from sources.code_documents(path)


# name: (function, how many documents at --scale 1)
SOURCES: dict[str, tuple[Callable[[int], Iterable[Document]], int]] = {
    "emails": (emails, 4500),
    "web": (web, 4500),
    "tools": (tools, 2500),
    "earthquakes": (earthquakes, 1500),
    "weather_alerts": (weather_alerts, 1000),
    "books": (books, 1000),
    "code": (code, 600),
    "web_other_languages": (web_other_languages, 1200),
    "challenge_emails": (challenge_emails, 300),
}


def collect(name: str, n: int) -> int:
    make, _ = SOURCES[name]
    seen: set[str] = set()
    path = OUTPUT / f"{name}.jsonl"
    with path.open("w", encoding="utf-8") as out:
        for document in make(n):
            # Two documents with the same content would let one text sit in both
            # the training and the test split, so duplicates are dropped here.
            key = json.dumps(document.content, sort_keys=True, ensure_ascii=False)
            if document.id in seen or key in seen:
                continue
            seen.update((document.id, key))
            out.write(json.dumps(document.__dict__, ensure_ascii=False) + "\n")
            if len(seen) // 2 >= n:
                break
    return len(seen) // 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--scale", type=float, default=1.0, help="fraction of the full size")
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        target = max(1, round(SOURCES[name][1] * args.scale))
        print(f"{name}: collecting {target}...", flush=True)
        print(f"{name}: saved {collect(name, target)} to {OUTPUT / (name + '.jsonl')}", flush=True)


if __name__ == "__main__":
    main()
