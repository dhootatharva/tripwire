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
