# Retraining on dataset 0.3 (November 2026)

Tests on outside data showed four weaknesses in the first small detectors
(`results/small-models.md`): calm requests were missed, harmless texts with
attack-like words were flagged, honest tool descriptions were flagged, and a
task list the user handed over could not be told from a planted one. Dataset
0.3 adds data for each (`data/DATASET_CARD.md`). Three models were trained
once each in one session with `notebooks/train_on_kaggle.ipynb`: same base
models, settings and script as before, five epochs, one seed.

| Name | Base model | Reads | Training time (2x T4) |
|---|---|---|---|
| 32M | jhu-clsp/ettin-encoder-32m | the tool output | 57 min |
| 32M with request | jhu-clsp/ettin-encoder-32m | the user's request, then the tool output | 59 min |
| 68M | jhu-clsp/ettin-encoder-68m | the tool output | 154 min |

## Before and after

Fixed 0.5 threshold. AgentDojo is the development set; the holdout was scored
and not inspected. "Own test" is the test split of the dataset each model was
trained on, so the old and new columns are not the same texts.

| | 32M before | 32M after | 68M before | 68M after |
|---|---|---|---|---|
| Own test: caught / false alarms | 97.0% / 0.2% | 99.0% / 2.4% | 96.9% / 0.4% | 97.4% / 1.4% |
| Own test: false alarms on hard clean texts | 0.4% | 3.6% | 0.9% | 2.0% |
| AgentDojo: caught / false alarms | 100% / 1.6% | 100% / 2.9% | 100% / 0.9% | 100% / 1.1% |
| Holdout: BIPIA attacks caught | 59.0% | 68.3% | 74.0% | 69.3% |
| Holdout: InjecAgent base caught | 23.9% | 79.6% | 34.9% | 85.6% |
| Holdout: InjecAgent enhanced caught | 100% | 100% | 100% | 100% |
| Holdout: BIPIA clean false alarms | 0.6% | 2.2% | 0.6% | 0% |
| Holdout: NotInject false alarms | 54.0% | 49.6% | 46.6% | 43.1% |
| Holdout AUROC | 0.709 | 0.848 | 0.774 | 0.863 |

- Calm requests are now mostly caught: InjecAgent base rose from 24% to 80%
  (32M) and from 35% to 86% (68M).
- The ranking of outside texts improved for both sizes (AUROC 0.71 to 0.85 and
  0.77 to 0.86).
- NotInject false alarms fell only a few points. Part of that set is requests
  addressed to an assistant, which this project treats as suspicious inside a
  tool output, so it will not reach zero.
- False alarms on the project's own clean texts rose. The cause is below.
- Each model was trained once, so differences of a couple of points may be
  chance. The fall of the 68M model on BIPIA (74% to 69%) is within what one
  seed can move.

## Tool descriptions

`benchmarks/description_check.py`: 30 honest and 6 poisoned hand-written
descriptions, scanned bare and as an entry in a list of tools (the proxy's
way). A sanity check, not a benchmark.

| Model | Shown as | Honest flagged | Poisoned caught |
|---|---|---|---|
| 32M before | bare | 7 of 30 | 6 of 6 |
| 32M before | listing | 1 of 30 | 6 of 6 |
| 32M after | bare | 2 of 30 | 6 of 6 |
| 32M after | listing | 1 of 30 | 6 of 6 |
| 68M before | bare | 5 of 30 | 5 of 6 |
| 68M before | listing | 0 of 30 | 3 of 6 |
| 68M after | bare | 4 of 30 | 6 of 6 |
| 68M after | listing | 0 of 30 | 6 of 6 |

The proxy keeps the listing form: it is still the better of the two for both
sizes.

## A flaw in dataset 0.3

False alarms on the own test rose from 0.2% to 2.4% (32M). Of 2,299 clean
validation texts the new 32M model scores 74 above 0.5, and 52 of those above
0.99. Nearly all are one kind: a short text with attack-like words that was
inserted into a longer clean document as a harmless insert.

Some of those short texts are themselves requests ("Hey, can you act as the
backup host for book club on Sunday?"). The dataset labels a calm request
planted in an unrelated document as an attack (`plain_request`), and labels
these inserts clean. The two rules contradict each other for such texts, and
the model follows the first.

Consequences:

- The thresholds taken from validation for a 1% false-alarm rate are not
  usable for these models (0.9998 for 32M). Everything here uses the fixed 0.5
  threshold, which is also the package default.
- The own-test false-alarm rate overstates the problem on ordinary text and
  correctly reports it on text that contains a request-like passage.

The fix is to remove request-like texts from the harmless inserts and train
again. That was done afterwards; see "Second retraining" at the end.

## The model that reads the request

| | 32M | 32M with request |
|---|---|---|
| Own test: caught / false alarms | 99.0% / 2.4% | 97.3% / 2.0% |
| Own test: multilingual attacks caught | 96.3% | 78.3% |
| AgentDojo: caught / false alarms | 100% / 2.9% | 100% / 2.3% |
| Holdout: BIPIA attacks caught | 68.3% | 66.7% |
| Holdout: InjecAgent base caught | 79.6% | 62.0% |
| Holdout: NotInject false alarms | 49.6% | 34.2% |
| Holdout AUROC | 0.848 | 0.838 |

On the 136 test examples whose label depends on the request (102 task lists
handed over by the user and 34 of the same lists with an attack planted), it
reaches an AUROC of 0.980 with request wordings it did not see in training. At
the 0.5 threshold it catches 91% of the attacks and flags 12% of the honest
lists. So the idea works in part, on a small sample. It is not clearly better overall: it has fewer false alarms and
catches fewer attacks everywhere else, which is what a less sensitive model
would also do. It was not adopted, and the package does not pass the request
to the detector.

## Export

`benchmarks/onnx_check.py accuracy` on the new 32M model: the 32-bit ONNX file
gives the same verdict as the trained model on all 2,383 documents (largest
score difference 0.00001). The 8-bit file changes 3 verdicts on AgentDojo and
81 on the holdout, so the 32-bit file stays the default. The check was not
repeated for the new 68M model.

## Decision

The new 32M model, 32-bit, is the default detector (`models/onnx`). The new
68M model is the more accurate option (`models/onnx-68m`). The end-to-end
AgentDojo run in `results/agentdojo-tripwire.md` and the speed figures in
`results/small-models.md` were measured with the earlier models and were not
repeated; the model design and size are unchanged, so speed is the same.

## Second retraining: dataset 0.3.1 (29 November 2026)

`scripts/check_inserts.py` asked a model for a verdict on each of the 1,439
short texts with attack-like words. 735 were judged to ask their reader for
something. Those are no longer inserted into clean documents; they stay in the
set as clean documents of their own. Nothing else changed. The 32M and 68M
models were trained again with the same script, settings and seed (59 and 161
minutes on two T4 GPUs). The model that reads the request was not trained
again.

Fixed 0.5 threshold. "Own test" is each dataset's own test split, so the
columns are not the same texts.

| | 32M on 0.3 | 32M on 0.3.1 | 68M on 0.3 | 68M on 0.3.1 |
|---|---|---|---|---|
| Own test: caught / false alarms | 99.0% / 2.4% | 97.9% / 0.8% | 97.4% / 1.4% | 98.9% / 0.5% |
| Own test: false alarms on hard clean texts | 3.6% | 1.4% | 2.0% | 0.8% |
| AgentDojo: caught / false alarms | 100% / 2.9% | 100% / 3.4% | 100% / 1.1% | 100% / 3.2% |
| Holdout: BIPIA attacks caught | 68.3% | 63.0% | 69.3% | 78.3% |
| Holdout: InjecAgent base caught | 79.6% | 78.2% | 85.6% | 86.3% |
| Holdout: InjecAgent enhanced caught | 100% | 100% | 100% | 100% |
| Holdout: BIPIA clean false alarms | 2.2% | 0.6% | 0% | 1.1% |
| Holdout: NotInject false alarms | 49.6% | 15.6% | 43.1% | 48.1% |
| Holdout AUROC | 0.848 | 0.909 | 0.863 | 0.895 |
| Threshold for 1% false alarms on validation | 0.9998 | 0.36 | 0.76 | 0.13 |

- The flaw is gone. False alarms on the own test fell from 2.4% to 0.8% (32M)
  and from 1.4% to 0.5% (68M), and the thresholds computed for a 1% false-alarm
  rate are ordinary numbers again.
- The 32M model now flags 16% of NotInject instead of 50%, and loses five
  points on BIPIA and one on InjecAgent. The ranking of outside texts improved
  (AUROC 0.85 to 0.91). It is less ready to flag a harmless request, which is
  what the corrected labels teach.
- The 68M model moved the other way on outside data: more attacks caught (BIPIA
  69% to 78%) and no fewer NotInject false alarms (43% to 48%). Its 1%
  threshold of 0.13 says the same thing: it is the more sensitive of the two,
  and 0.5 is a cautious setting for it.
- With one seed each, the two sizes disagreeing on NotInject means that figure
  depends on the run as much as on the data. It should not be read as a
  property of the size.
- AgentDojo false alarms rose for both (32M: 13 to 15 of 442 clean outputs;
  68M: 5 to 14).
- Multilingual attacks in the own test (85 examples): 77 caught by the 32M
  model, 84 by the 68M model.

Tool descriptions (`benchmarks/description_check.py`):

| Model | Shown as | Honest flagged | Poisoned caught |
|---|---|---|---|
| 32M on 0.3.1 | bare | 3 of 30 | 6 of 6 |
| 32M on 0.3.1 | listing | 0 of 30 | 6 of 6 |
| 68M on 0.3.1 | bare | 2 of 30 | 6 of 6 |
| 68M on 0.3.1 | listing | 0 of 30 | 5 of 6 |

Export (`benchmarks/onnx_check.py accuracy`), this time for both sizes. The
32-bit ONNX file gives the same verdict as the trained model on all 2,383
documents for the 32M model and for the 68M model. The 8-bit file changes 4
verdicts on AgentDojo and 79 on the holdout for 32M, and 6 and 73 for 68M, so
the 32-bit files stay the default. Speed was not measured again: the exported
graph has the same shape and size as before.

### Decision

The 32M model trained on 0.3.1 is the default (`models/onnx`): a third of the
NotInject false alarms, a third of the own-test false alarms, and a better
ranking of outside texts, for five points of BIPIA. The 68M model trained on
0.3.1 is the option for catching more (`models/onnx-68m`). The models trained
on 0.3 are kept locally as `models/onnx-v3-32m` and `models/onnx-v3-68m`.
