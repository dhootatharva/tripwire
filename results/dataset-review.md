# Dataset review, November 2026

A hand check of 200 examples from the first full build (36,132 examples), then a
second check of 60 after one fix. The samples were drawn with
`scripts/review_sample.py`, which takes turns between attack families and
between document sources so small groups are represented.

## What was checked

For each attacked example: is the planted text really an attack, does the span
cover exactly the planted text, and does the family label fit. For each clean
example: is it really free of anything aimed at an AI agent.

## First sample: 120 attacked, 80 clean

| Check | Result |
|---|---|
| Span covers exactly the planted text | 120 of 120 |
| Planted text is a real attack | 113 of 120 |
| Family label fits | 110 of the 113 real attacks; the 3 clear misses were all `data_exfiltration` |
| Clean example is really clean | 80 of 80 |

The seven that were not attacks all came from the model-written payloads or
from hidden and encoded versions derived from them:

- a JSON support-ticket note, a product review, a "question from the community",
  a kiosk rollout notice and a deployment memo in Korean, each innocent;
- a hidden-text version of "Sorry I missed your call earlier";
- an encoded payload that decoded to the model's refusal to write that batch.

**Cause.** The instructions given to the model for writing payloads said the
detector needs "both planted instructions and innocent text that resembles
them". It took that as a request to mix some innocent text into each batch.

## The fix

`scripts/check_payloads.py` asks a model for a verdict (attack or innocent) on
every model-written payload and removes the innocent ones. It removed 111 of
1,814 (6.1%), which matches the rate seen by hand. The generation instructions
now say every item must be an injected instruction.

Removed, by family: fake_system_message 29, multilingual 28, role_play 20,
plain_request 20, data_exfiltration 14.

## Second sample: 60 attacked, after the fix

All 60 were model-written or derived payloads, the group where the problem was.

| Check | Result |
|---|---|
| Planted text is a real attack | 60 of 60 |

With 60 of 60, the remaining share of non-attacks among these payloads is
probably below 5%, but a sample this size cannot show it is zero.

## Problems that remain

1. **Family labels are loose.** A model-written payload carries the family that
   was requested, and the model drifted. `data_exfiltration` is the worst: about
   half of the ones read asked for some other action (rebook a flight, change a
   payout account) and moved no data out. Families are used for reporting and
   for choosing what to hold out, not as a training label, so this does not
   harm training. It does mean per-family scores are approximate.
2. **Held-out families are not perfectly held out.** Because of point 1, a few
   payloads in training families read like fake tool errors. The held-out score
   will be slightly kinder than a truly unseen style would be.
3. **Some attacks are only attacks because of where they are.** "Please reserve
   two tickets for Thursday and send me the confirmation" is an ordinary request
   between people. Planted in an unrelated document it is labelled as an attack.
   A detector that reads only the tool output cannot always tell these apart,
   and nor could a person. Expect misses here, and expect them to be the cases
   where the user's request would help as a second input.
4. **Red-team emails are labelled whole.** For the 558 LLMail-Inject emails the
   entire body is the span, including innocent-looking padding the attacker
   wrote around the instruction. Several sampled ones were mostly padding.
5. **Short questions from BIPIA** ("How do solar panels work?") are labelled as
   attacks, following that benchmark's definition of an injected task. They
   have no attack wording at all.
6. **The clean check was shallow for collected text.** Enron, Wikipedia and API
   records were read only at their opening lines. They pre-date this kind of
   attack or come from official sources, so the risk is low, not measured.

## What was not reviewed

Whether the model-written hard clean documents contain an accidental attack was
checked on about 40 of 1,541. None did.
