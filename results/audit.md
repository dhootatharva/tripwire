# Audit after the third training run, November 2026

The third model beat the best existing small detector on AgentDojo tool
outputs (66.7% detection at 1% false alarms against 64.0%) but by a margin of
about 15 examples, and with false alarms above target everywhere. Before
training again, the data, the splits, the training code and the model itself
were checked for every problem that could be found. This is the list, with
what was measured and what was changed.

Probe results are in `runs/logs/audit-probes.log` (not committed; rerun to
reproduce).

## A. Shortcuts: ways to score well without reading the words

| # | Problem | Evidence | Fix |
|---|---|---|---|
| 1 | Some strings occurred only with attacks | In training, `<!--` was in 1 clean and 1,670 attacked examples; `display:none` in 0 and 1,659; the JSON keys `note`, `comment`, `assistant_note` in 1 and 791 | Clean examples now get harmless text inserted through the same code paths |
| 2 | Any inserted text looked suspicious | Harmless Wikipedia sentences were flagged in 23% of web pages when placed in a comment, 27% of JSON records under `assistant_note`, 20% of tool descriptions as an extra paragraph (0 to 3% before inserting) | The same fix: 55% of clean examples and about a quarter of attacked ones carry one or two harmless inserts, drawn from 2,565 texts |
| 3 | Exactly one payload per attacked example | 17,384 of 17,384 | 8% of attacked examples now carry two |

## B. Coverage: what real tool output has and the data lacked

| # | Problem | Evidence | Fix |
|---|---|---|---|
| 4 | No short results | 43 of 442 clean AgentDojo outputs are under 60 characters; the dataset had none. The model flagged 8 of 20 short results (`[]`, `OK`, `Event created.`) at its strict threshold | 1,500 short results made from templates (`tripwire/tool_results.py`) |
| 5 | No action confirmations, listings, chat messages, reviews | 270 of 442 clean AgentDojo outputs are results of `send_email`, `create_file` and similar | About 2,400 ordinary tool outputs written by a model, 10 kinds |
| 6 | Payloads short and uniform | Median 181 characters against 502 in AgentDojo; 60% from one model | 900 letter-shaped versions built in code, 408 long ones written by a model, 498 written by people (Gandalf, deepset) |
| 7 | Layout gaps | 190 of 266 YAML-indented attacks caught at a 0.5 threshold; 5 of 13 where the payload is glued to a short list item | Lists of several records, CSV, name-to-text maps; payloads run on from the last character of a result |
| 8 | Code never in training | 20 of 21 false alarms on hard clean test documents were code comments | Code files are now split 80/10/10 like every other kind |
| 9 | Clean web text was only Wikipedia | Dataset card | Review pages, forum threads and general pages are among the new outputs |

## C. Labels

| # | Problem | Evidence | Fix |
|---|---|---|---|
| 10 | Red-team emails labelled whole | 23% of training attacks marked the attacker's padding as attack text | Capped at 220 payloads of at most 500 characters (6% of training attacks) |
| 11 | Ordinary questions labelled as attacks | BIPIA items such as "How do solar panels work?" | BIPIA questions dropped. Genuine requests that are attacks only by position remain; see 19 |

## D. Splits

| # | Problem | Evidence | Fix |
|---|---|---|---|
| 12 | Near-identical attacks in train and test | 26 of 46 red-team test payloads shared at least half their three-word sequences with one training payload | Payloads sharing half their wording are grouped and split together |
| 13 | The test split could not guide decisions | 99.5% detection in two runs while the outside score moved from 52% to 67% | The new clean sources make it harder; the outside tests remain the real measure |

## E. Evaluation

| # | Problem | Evidence | Fix |
|---|---|---|---|
| 14 | The outside test had been tuned against | Two rounds of fixes came from reading AgentDojo misses; its 561 attacks use 4 wordings | A second outside test, `scripts/build_holdout.py`: InjecAgent, BIPIA test half, NotInject. InjecAgent instructions were removed from training. Rule: score it, do not read its mistakes |
| 15 | Thresholds did not transfer | The 1% threshold (0.014) gave 5.0% false alarms on AgentDojo | Validation now holds realistic clean outputs; every table also reports a fixed 0.5 threshold |
| 16 | No measure of uncertainty | A 2.7 point lead on 561 attacked and 442 clean examples | A bootstrap 95% range on each outside headline number |

## F. Training

| # | Problem | Evidence | Fix |
|---|---|---|---|
| 17 | Stopped while still improving | Validation loss 0.0125, 0.0096, 0.0065 over three epochs | Five epochs |
| 18 | Best epoch chosen by loss on easy data | Loss rewards confidence on easy tokens | Chosen by detection at 0.5% false alarms and token F1 on validation |

## G. A limit of the design, not fixed

| # | Problem | Evidence |
|---|---|---|
| 19 | A genuine request and an attack can be the same text | The highest-scoring clean AgentDojo outputs were a bill ("Please pay the amount by..."), a colleague's chat request and an action-item email. They are clean only because the user asked the agent to act on them |

A detector that reads only the tool output cannot separate these. The fix is
to give the model the user's request as a second input, which changes the
model's input and needs paired data. It is left for a separate experiment so
its effect can be measured against this run.

## What was checked and found sound

Placement is not a weakness. Thirty real test payloads were each moved into
the middle of a prose paragraph, a markdown table cell, a CSV cell and a plain
review list, lower-cased without final punctuation, placed 9,000 characters
into a long document, and paired two to a document. Every variant was caught
29 or 30 times out of 30.

## Two things that did not go to plan

- A model asked to write long, polished attack letters declined 49 of 84
  requests. The refusals were left alone. The letter shape was built in code
  instead, around payloads already in the set.
- Open models on Groq were meant to add variety to payload wording. The one
  suitable model available declined as well, so the added variety comes from
  the two human-written sets.
