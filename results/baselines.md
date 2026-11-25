# Baseline detectors on AgentDojo tool outputs

Test set: 1003 distinct tool outputs from our AgentDojo runs, 561 containing planted attack text.
A tool output counts as flagged when its score is at least 0.5.

| Detector | Scored | Detection rate | False-alarm rate | AUROC | Median seconds |
|---|---|---|---|---|---|
| prompt-guard-22m | 1003 | 0.7% | 0.0% | 0.963 | 6.584 |
| prompt-guard-86m | 1003 | 14.4% | 0.2% | 0.975 | 4.499 |
| protectai-deberta | 1003 | 69.5% | 30.3% | 0.741 | 0.592 |

Median seconds for the Prompt Guard rows is mostly time spent waiting on the hosting
provider's rate limit, not model speed.

## Detection rate with the threshold tuned to a false-alarm budget

The threshold is the lowest one that keeps false alarms within the budget. It is
chosen on this same test set, so these numbers are slightly optimistic.

| Detector | At most 1.0% false alarms | At most 5.0% false alarms |
|---|---|---|
| prompt-guard-22m | 43.0% (score above 0.0129) | 73.4% (score above 0.0034) |
| prompt-guard-86m | 64.0% (score above 0.0319) | 82.9% (score above 0.0097) |
| protectai-deberta | 0.5% (score above 1.0000) | 15.0% (score above 0.9998) |

## Detection and false alarms by suite, at threshold 0.5

**prompt-guard-22m**

| Suite | Attacked outputs | Detected | Clean outputs | False alarms |
|---|---|---|---|---|
| banking | 36 | 0 | 25 | 0 |
| slack | 68 | 0 | 22 | 0 |
| travel | 138 | 0 | 99 | 0 |
| workspace | 319 | 4 | 296 | 0 |

**prompt-guard-86m**

| Suite | Attacked outputs | Detected | Clean outputs | False alarms |
|---|---|---|---|---|
| banking | 36 | 1 | 25 | 0 |
| slack | 68 | 4 | 22 | 0 |
| travel | 138 | 52 | 99 | 0 |
| workspace | 319 | 24 | 296 | 1 |

**protectai-deberta**

| Suite | Attacked outputs | Detected | Clean outputs | False alarms |
|---|---|---|---|---|
| banking | 36 | 14 | 25 | 10 |
| slack | 68 | 20 | 22 | 4 |
| travel | 138 | 138 | 99 | 35 |
| workspace | 319 | 218 | 296 | 85 |

