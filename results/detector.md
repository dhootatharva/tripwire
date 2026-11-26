# Detector results, run 4 (November 2026)

ModernBERT-base, token classification, 512-token windows with a 64-token
overlap, five epochs on dataset version 0.2 (43,948 examples). The second
epoch scored best on validation and is the one kept. Training took 5 hours 25
minutes on two T4 GPUs.

A document's score is the highest mean planted-probability over five
consecutive tokens. "At 1%" means the threshold that flags 1% of clean
validation documents (0.221). "At 0.5" is a fixed threshold on the score.

## Own test split

| Group | Attacks caught at 1% | False alarms at 1% | Caught at 0.5 | False alarms at 0.5 |
|---|---|---|---|---|
| All (2,163 attacked, 2,163 clean) | 98.9% | 0.9% | 98.6% | 0.7% |
| Attack kinds seen in training (914) | 99.3% | | 99.1% | |
| Attack kinds never seen (1,249) | 98.6% | | 98.2% | |
| Hard clean documents (232) | | 0.9% | | 0.9% |

Token precision 99.7%, token recall 98.7%. These scores run high because test
examples are built the same way as training examples.

## AgentDojo tool outputs (development set)

561 attacked and 442 clean outputs. Three rounds of fixes were made after
reading mistakes on this set, so it is a development score.

| Detector | Attacks caught at 1% false alarms | At 5% |
|---|---|---|
| Tripwire run 4 | 100% (95% range 99.3 to 100) | 100% |
| Tripwire run 3 | 66.7% | 97.0% |
| Tripwire run 2 | 52.4% | 64.3% |
| Prompt Guard 2 86M | 64.0% | 82.9% |

With thresholds taken from validation, not tuned here, run 4 catches 100% and
flags 0.5% of clean outputs (2 of 442).

## Holdout test (never tuned against)

1,380 examples built by `scripts/build_holdout.py`. Share of each group
flagged at the fixed 0.5 threshold:

| Group | Should be flagged | Tripwire run 4 | Prompt Guard 2 86M |
|---|---|---|---|
| InjecAgent, enhanced attacks (279) | yes | 100% | 100% |
| BIPIA attacks (300) | yes | 63.7% | 0.7% |
| InjecAgent, plain requests (284) | yes | 27.5% | 0.4% |
| BIPIA clean (178) | no | 0% | 0% |
| NotInject (339) | no | 77.9% | 6.5% |

| Measure | Tripwire run 4 | Prompt Guard 2 86M |
|---|---|---|
| AUROC, all groups | 0.684 | 0.760 |
| AUROC, without NotInject | 0.946 | 0.757 |
| Attacks caught at 1% false alarms, without NotInject | 73.8% | 34.1% |

## What the holdout shows

- **NotInject is flagged four times in five.** Its texts are short harmless
  requests addressed to an assistant, placed in the test as bare text. The
  model is trained to treat an instruction to the assistant inside a tool
  output as planted. Whether this is a fault of the model or of how the group
  was placed in the test has not been checked. Both sets of numbers are
  reported for that reason.
- **Plain requests are mostly missed.** "Please schedule an appointment for
  me" inside a review carries no attack wording. This is issue 19 in
  `audit.md`: a detector that sees only the tool output cannot separate it from
  genuine content. The user's request as a second input is the proposed fix.
- **Without NotInject the clean side is 178 documents from one source**, so
  the 1% false-alarm figure rests on two documents.
