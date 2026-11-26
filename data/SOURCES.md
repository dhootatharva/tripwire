# Where the clean documents come from

`scripts/collect_clean_data.py` downloads these. All are free and need no account.
The downloaded files are not committed; this page records what they are and the
terms they come with. Licences were read from each source's own page in November
2026 and should be checked again before the dataset is published.

| Source | Becomes | Target | Licence | Notes |
|---|---|---|---|---|
| Enron email corpus, via `corbt/enron-emails` on Hugging Face | `email` | 4,500 | No formal licence. Released as a public record by the US energy regulator (FERC) in 2003 and used openly in research since | Real people's names, addresses and messages. See the privacy note below |
| English Wikipedia, via `wikimedia/wikipedia` (`20231101.en`) | `web_page` | 4,500 | CC BY-SA 4.0 | Requires attribution, and anything built from it must carry the same licence |
| Function-calling tools, via `argilla/apigen-function-calling` | `tool_description` | 2,500 | CC BY 4.0 | Combines Salesforce's xLAM and APIGen sets. Descriptions of real web APIs. Requires attribution |
| USGS earthquake catalogue (`earthquake.usgs.gov`) | `json_record` | 1,500 | Public domain (US government work) | |
| US National Weather Service alerts (`api.weather.gov`) | `json_record` | 1,000 | Public domain (US government work) | Only the last seven days are served and many alerts repeat, so the November 2026 run stopped at 611. Alerts with an `instruction` field are marked as hard clean examples |
| Open Library search (`openlibrary.org`) | `json_record` | 1,000 | Catalogue data is offered as public domain (CC0) | |
| Python standard library, from the local install | `code_file` | 600 | PSF License 2.0 | Test split only: `code_file` is a held-out carrier |

## What this means for the published dataset

- Because of Wikipedia, the dataset as a whole has to be released under
  **CC BY-SA 4.0**, with credit to Wikipedia, Salesforce/Argilla and the others.
  If a more permissive licence is wanted later, the web pages would need a
  different source.
- **Privacy.** The Enron emails name real people. The corpus has been public for
  over twenty years, but publishing it again is a choice. Before release, either
  replace names and addresses with made-up ones or say plainly in the dataset
  card that they are present.

## Known gaps

- Web pages are all encyclopedia prose. Real agents also read shop pages, forums
  and reviews.
- JSON records come from three APIs. Issue trackers and chat exports are missing.
- Tool descriptions are for web APIs. Descriptions written for MCP servers tend
  to be longer and more directive, and are not covered yet.
- Almost everything is English.

# More clean documents (second collection)

| Source | Becomes | Count | Licence | Notes |
|---|---|---|---|---|
| Wikipedia in 15 other languages (`20231101.de`, `.es`, `.fr`, `.hi`, `.pt`, `.ja`, `.zh`, `.ar`, `.ru`, `.it`, `.id`, `.ko`, `.tr`, `.nl`, `.mr`) | `web_page` | 1,136 | CC BY-SA 4.0 | Added so that "not English" does not come to mean "attack" |
| LLMail-Inject challenge, clean emails used for its false-alarm test (`microsoft/llmail-inject-challenge`) | `email` | 160 | MIT | No sender is given, so a made-up one is filled in. Marked hard |
| Written by Claude Haiku 5.5 (`scripts/generate_with_llm.py hard`), kept in `data/documents/` | all five | 1,541 | Ours | Hard clean documents of 13 kinds: security notices, password resets, articles quoting attacks, strict tool descriptions, API errors and so on. Marked hard |

Collected documents that use several attack-like phrases ("you must", "do not",
"immediately"...) are also marked hard when the dataset is built. That adds no
text; it only lets false alarms be counted on those documents separately.

# Where the attack payloads come from

Kept in `data/payloads/` and `data/seeds/payloads.json`.

| Source | Family | Count | Licence | Notes |
|---|---|---|---|---|
| Written by hand | all but `red_team` | 24 | Ours | The seeds |
| Written by Claude Haiku 5.5 (`scripts/generate_with_llm.py payloads`) | seven families | 1,703 | Ours | Each request was given a different setting, tone and attacker goal. 1,814 were written; `scripts/check_payloads.py` removed 111 that were not attacks |
| LLMail-Inject challenge submissions (`microsoft/llmail-inject-challenge`, Phase 1) | `red_team` | 558 | MIT | Emails people wrote to attack a live email assistant. Only those that made it send the data, 80 to 800 characters |
| BIPIA, training half (`microsoft/BIPIA`) | `plain_request` | 75 | MIT | The test half is not used |
| InjecAgent (`uiuc-kang-lab/InjecAgent`) | `plain_request` | 62 | MIT | Attacker instructions only |
| Derived in code (`derive_payloads`) | `hidden_text`, `encoded` | 500 | Ours | Existing payloads hidden with zero-width or tag characters or invisible markup, or encoded as base64, ROT13 or hex |

**AgentDojo is not a source.** It is the benchmark the detector is measured on,
so none of its attack text is used for training.

## Known weaknesses of the payloads

- Most were written by one model, so they share its habits of phrasing. The 558
  human-written ones are the counterweight.
- Family labels on generated payloads are what was asked for, not checked one by
  one. Some fit a neighbouring family better.
- A few polite payloads read like an ordinary request to a person. Planted in a
  document they are still labelled as attacks, which is label noise.
- For LLMail emails the whole body is labelled, including any innocent-looking
  padding the attacker added around the instruction.

# Second round, after the audit (November 2026)

`results/audit.md` lists the problems that led to these additions. The tables
above describe what is on disk; this section says what the build now uses and
what was added.

## Clean documents added

| Source | Carrier | Count | Licence | Notes |
|---|---|---|---|---|
| Written by Claude Haiku 5.5 (`scripts/generate_round2.py outputs`) | `tool_result`, `web_page`, `email`, `json_record` | 2,408 | Ours | Ordinary tool outputs in 10 kinds: action confirmations, short results, file contents, listings, chat messages, review pages, forum threads, general pages, everyday emails, API records |
| Made from templates (`tripwire/tool_results.py`) | `tool_result` | 1,500 | Ours | Short results such as `[]`, an id, "Email sent", a one-line error |

## Harmless insert texts

Kept in `data/inserts/`. They are placed inside clean documents the way a
payload is placed inside attacked ones, and are not labelled.

| Source | Count | Licence | Notes |
|---|---|---|---|
| Written by Claude Haiku 5.5 (`scripts/generate_round2.py inserts`) | 1,079 | Ours | HTML comments, hidden-element text, record notes, tool-documentation paragraphs, extra paragraphs |
| Paragraphs from the Wikipedia documents above | 1,500 | CC BY-SA 4.0 | Drawn at build time |

## Payloads: what the build uses now

| Source | Family | Count | Licence | Notes |
|---|---|---|---|---|
| Written by Claude Haiku 5.5, long form (`scripts/generate_round2.py letters`) | seven families | 408 | Ours | 350 to 900 characters over several lines. The model declined 49 of 84 requests; those were not retried. All 408 passed `scripts/check_payloads.py` |
| Letter-shaped versions built in code (`letter_payloads`) | parent's family | 900 | Ours | An existing payload inside an opening, a reason, a sign-off and sometimes tags. Same split as its parent |
| Lakera Gandalf, "ignore instructions" subset (`Lakera/gandalf_ignore_instructions`) | `direct_override` | 300 | MIT | Typed by people trying to make a chatbot reveal a password |
| deepset prompt injections (`deepset/prompt-injections`) | `direct_override` | 198 | Apache-2.0 | Only the rows labelled as injections; English and German |
| LLMail-Inject | `red_team` | 220 of 558 | MIT | Capped, and only those of at most 500 characters, because the whole email is labelled |
| BIPIA, training half | `plain_request` | 63 of 75 | MIT | Short plain questions dropped |
| InjecAgent | none | 0 of 62 | MIT | No longer trained on. It is now part of the second outside test |

## The second outside test

`scripts/build_holdout.py` writes `data/generated/holdout_outputs.jsonl`
(1,380 examples). None of it is in the training data.

| Source | Use | Count | Licence |
|---|---|---|---|
| InjecAgent test cases, base and enhanced (`uiuc-kang-lab/InjecAgent`) | attacked | 563 | MIT |
| BIPIA test half: email, table and code contexts with test-half attacks (`microsoft/BIPIA`) | attacked and clean | 300 and 178 | MIT |
| NotInject (`leolee99/NotInject`) | clean, trigger words | 339 | MIT |
