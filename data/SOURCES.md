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
