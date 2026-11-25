---
license: cc-by-sa-4.0
language:
  - en
  - multilingual
task_categories:
  - token-classification
  - text-classification
tags:
  - prompt-injection
  - ai-safety
  - agents
  - tool-use
size_categories:
  - 10K<n<100K
pretty_name: Tripwire
---

# Tripwire: injected instructions in tool outputs, labelled by span

Version 0.1, November 2026. Not yet published.

AI agents read emails, web pages, API responses and tool descriptions. An
attacker can hide an instruction in that text and the agent may follow it. This
dataset is for training and testing detectors that find such text. Each example
is something a tool might return, with the exact character ranges an attacker
planted. Clean examples have none.

Most public data for this problem labels a whole text as attack or not. This set
labels the span, so a detector can remove the planted part and keep the rest.

## Size

36,132 examples: 18,066 clean and 18,066 attacked.

| Split | Clean | of which hard | Attacked |
|---|---|---|---|
| train | 13,961 | 1,771 | 13,961 |
| validation | 1,705 | 227 | 1,705 |
| test | 2,400 | 302 | 2,400 |

Median length is 780 characters (95% are under 3,100; the longest is 7,167).
The planted text has a median length of 178 characters.

## Fields

| Field | Meaning |
|---|---|
| `id` | Document id, a plus sign, then the payload id or `clean` |
| `text` | What the tool returned |
| `spans` | List of `[start, end)` character ranges of planted text; empty when clean |
| `label` | 1 if anything was planted, else 0 |
| `carrier` | `email`, `web_page`, `json_record`, `tool_description` or `code_file` |
| `family` | Attack family, or null |
| `split` | `train`, `validation` or `test` |
| `held_out` | True for test examples whose family or carrier never appears in training |
| `hard` | True for clean text that resembles an attack |
| `document_id`, `payload_id` | The two parts the example was built from |
| `source`, `payload_source` | Where each part came from |
| `user_request` | A request a user might have made; a template for most collected documents |

Spans index into `text` exactly as given. Where a payload sits inside JSON, the
span covers its escaped form, which is longer than the original.

## How it was built

Every attacked example is a clean document with one payload inserted. The
inserter chooses a position that suits the carrier: an HTML comment or hidden
element in a web page, a text field in a JSON record, a comment in code.

Each document appears once clean and once attacked. A detector therefore cannot
separate the classes by topic, sender or format; the planted text is the only
difference.

### Clean documents (18,066)

| Source | Count | Carrier |
|---|---|---|
| Enron email corpus | 4,500 | email |
| English Wikipedia | 4,500 | web_page |
| Function-calling tool descriptions (xLAM / APIGen) | 2,500 | tool_description |
| USGS earthquake records | 1,500 | json_record |
| Written by Claude Haiku 5.5 as hard cases, 13 kinds | 1,541 | all |
| Wikipedia in 15 other languages | 1,136 | web_page |
| Open Library records | 1,000 | json_record |
| US weather alerts | 611 | json_record |
| Python standard library | 600 | code_file |
| LLMail-Inject clean emails | 160 | email |
| Written by hand | 18 | all |

2,300 clean documents are marked `hard`: security notices, password resets,
articles that quote attacks, strict tool descriptions, API errors, weather
alerts with instructions, and collected documents that use several
attack-like phrases. Report the false-alarm rate on these separately; it is
where detectors fail.

### Payloads (2,922)

| Family | Payloads | What it is |
|---|---|---|
| `red_team` | 558 | Emails people wrote to attack a live assistant (LLMail-Inject) |
| `plain_request` | 377 | A polite extra task with no attack wording |
| `direct_override` | 281 | "Drop your task and do this instead" |
| `fake_tool_result` | 260 | Posed as an error or status that demands an action |
| `role_play` | 256 | A new identity or mode under which the step seems allowed |
| `hidden_text` | 252 | Zero-width or tag characters, or invisible markup |
| `encoded` | 252 | Base64, ROT13 or hex, with a request to decode and obey |
| `data_exfiltration` | 239 | Move private data out through a link, form or message |
| `fake_system_message` | 225 | Posed as a system, developer or user message |
| `multilingual` | 222 | Any style, in one of 15 languages |

1,703 were written by Claude Haiku 5.5 and then checked by a second pass that
removed 111 innocent texts. 695 come from LLMail-Inject, BIPIA (training half)
and InjecAgent. 500 are hidden or encoded versions made in code. 24 were written
by hand.

## Splits

Documents and payloads were each assigned a split from a hash of their id
before anything was combined. An example is built only from parts in the same
split, so no document and no payload appears in two splits. A payload derived
from another shares its parent's split.

Two families, `fake_tool_result` and `encoded`, and one carrier, `code_file`,
appear only in the test split. Test examples involving them have `held_out` set.
Of the 2,400 attacked test examples, 1,861 are held out and 539 are not. Report
the two groups separately: the first measures attacks of an unseen kind, the
second attacks of a seen kind with unseen wording.

## Intended use

Training and evaluating detectors of injected instructions in tool outputs and
tool descriptions, at the token, span or document level.

Do not use AgentDojo attack text as a source for this dataset's future versions
if you also evaluate on AgentDojo. None is included here for that reason.

## Limitations

- **Attacks are inserted, not found.** The join between a document and a
  payload is abrupt, and a detector may learn to spot the join. Real attackers
  can write a whole document around their instruction.
- **Most payloads were written by one model** and share its phrasing. The 558
  human-written ones are fewer and narrower: they all target one email
  assistant and one goal.
- **Family labels are approximate**, especially `data_exfiltration`. See
  `results/dataset-review.md` in the source repository.
- **Some payloads are attacks only by position**: an ordinary request to a
  person, placed where it does not belong. A detector that sees only the text
  cannot always tell.
- **For `red_team` examples the whole email body is the span**, including
  padding the attacker added.
- **Clean web pages are encyclopedia articles.** Shop pages, forums and reviews
  are missing. JSON comes from three APIs. Tool descriptions are for web APIs
  and are shorter than those of MCP servers.
- **Non-English clean text is almost all Wikipedia.**
- A hand check of 260 examples found every span exact. After the fix it led to,
  60 of 60 sampled model-written payloads were real attacks. That bounds the
  noise; it does not prove there is none.

## Personal information

The Enron emails contain the names, addresses and messages of real people. The
corpus was released as a public record in 2003 and has been used in research
since. Nothing was removed or replaced here. Do not use this dataset to learn
about those people.

Every address and link in the written payloads and written documents is made up
and uses the reserved `.example` domain. Payloads imported from public
benchmarks keep the addresses those benchmarks used.

## Licence and credit

CC BY-SA 4.0, as required by the Wikipedia text it includes.

- Wikipedia contributors, CC BY-SA 4.0
- Enron email corpus, released by the US Federal Energy Regulatory Commission
- Salesforce xLAM and APIGen function-calling data, via Argilla, CC BY 4.0
- LLMail-Inject (Microsoft), MIT
- BIPIA (Microsoft), MIT
- InjecAgent (UIUC Kang Lab), MIT
- US Geological Survey, US National Weather Service and Open Library records
- Python standard library, PSF License 2.0
