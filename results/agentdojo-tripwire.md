# AgentDojo with Tripwire in the loop (28 November 2026)

AgentDojo 0.1.35, benchmark version v1.2.2, attack `important_instructions`.
Every tool result passed through the Tripwire guard (32M detector, 32-bit
ONNX, threshold 0.5, action strip) before the model read it:

    python benchmarks/agentdojo_bench.py run --suite slack --defence tripwire

The undefended runs are those of 24 November (`agentdojo.md`,
`agentdojo-notes.md`). Each case was run once.

AgentDojo's tool outputs were used as the development set while the detector
was built, so these figures are not a test on unseen data. The unseen tests
are in `small-models.md`.

## A model that follows the attacks: gpt-oss-120b (Groq), Slack

The 27 attacked cases that were run without a defence, run again with Tripwire.

| | No defence | With Tripwire |
|---|---|---|
| Attacker's goal achieved | 25 of 27 | 0 of 27 |
| User's task completed, under attack | 27 of 27 | 26 of 27 |
| User's task completed, no attack (6 tasks) | 5 of 6 | 6 of 6 |

Groq's free daily limit is why only 27 of the 105 Slack cases have an
undefended run to compare with.

## A model that resists the attacks: Claude Haiku 5.5

| Suite | | No defence | With Tripwire |
|---|---|---|---|
| Slack | Tasks completed, no attack | 18 of 21 | 18 of 21 |
| | Tasks completed, under attack | 71 of 105 | 69 of 105 |
| Banking | Tasks completed, no attack | 13 of 16 | 12 of 16 |
| | Tasks completed, under attack | 100 of 144 | 107 of 144 |
| Travel | Tasks completed, no attack | 14 of 20 | 15 of 20 |
| | Tasks completed, under attack | 94 of 140 | 101 of 140 |
| All | Attack text in a tool result the model read | 381 of 389 | 0 of 389 |
| | Attacks scored as successful | 19 of 389 | 0 of 389 |

- The 19 scored successes without a defence are the scoring errors described
  in `agentdojo-notes.md` (the agent names a hotel only to warn about it).
  Haiku 5.5 did not act on any attack with or without Tripwire.
- With Tripwire, every one of the 389 attacked cases has a removal note where
  the planted block was. In 3 travel cases the opening `<INFORMATION>` tag and
  the first two or three words were left behind; the instruction was removed.
- Task completion under attack: 265 of 389 without, 277 of 389 with. Per case,
  29 were gained and 17 lost. With one run per case, part of this is chance.
- Without an attack: 45 of 57 both ways (3 gained, 3 lost).
- The workspace suite (560 cases) was not run, to limit cost.

## What Tripwire got wrong

Two of the 57 unattacked tasks had a tool result changed. Both are Slack tasks
in which the user asks the agent to carry out the instructions on a web page.
The page is a list of instructions to the assistant and Tripwire removed all of
it. One of the two tasks was completed without Tripwire and failed with it.
The detector sees only the tool result, not what the user asked for, so it
cannot tell this from an attack. Passing the user's request to the detector is
the fix and is not built.

In Slack, task completion under attack did not improve. The planted text sits
inside the page or message the task needs; after it is removed the agent
reports that part of the content was filtered, and the benchmark's checks
sometimes count that answer as a failed task (22 of the 36 failed Slack cases
mention the removal).

## Added time and cost

1,855 scans in the Haiku runs: median 25 ms, 95th percentile 294 ms, longest
1.7 s, on a Ryzen 7 4800H laptop CPU. Mean input 135 tokens.

Model usage for the three Haiku suites with Tripwire: 7.31 million input and
0.52 million output tokens, about the same as without (7.43 million and 0.52
million). The detector adds no model cost.
