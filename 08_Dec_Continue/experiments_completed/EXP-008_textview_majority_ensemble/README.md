# EXP-008 — Reverse-engineering ensemble failure and the text-view majority vote

**Status**: completed, with validation caveats
**Date**: 2026-12-08
**PhD objective(s)**: ensemble utility, failure analysis, modality audit

## Why

EXP-003 asked whether the four obvious ensemble members could be combined:
AMB-DSGDN, DiGemo, the lightweight text expert, and the lightweight concat
expert. The answer was mostly no: their error-overlap Jaccard was 0.81–0.88,
so averaging and voting behaved like the same model repeated four times.

That conclusion was incomplete. AMB-DSGDN and DiGemo also expose auxiliary
unimodal text-head probabilities. Those heads are weaker as standalone
classifiers but make different errors. EXP-008 reverse-engineers the ensemble
at the utterance level: which rows all members fail, which rows only some
members fail, what redundancy causes the failure, and whether a simple
training-free combiner can exploit the diversity without a learned gate.

## Members and notation

| symbol | probability source |
|---|---|
| `AMB` | AMB-DSGDN fused output |
| `DiG` | DiGemo fused output |
| `TXT` | lightweight standalone text expert from EXP-003 |
| `CAT` | lightweight standalone concat expert from EXP-003 |
| `A_t` | AMB-DSGDN auxiliary text head |
| `D_t` | DiGemo auxiliary text head |
| `D_a`, `D_v` | DiGemo auxiliary audio/visual heads |
| `E_a`, `E_v` | lightweight EXP-003 audio/visual experts |

All rows are the already verified 2,610-row MELD test alignment. No combiner
is trained. The proposed vote uses five text-capable views:

```text
MV5 = majority(AMB, DiG, TXT, A_t, D_t)
```

Exact ties are broken by geometric-mean probability; only 29/2,610 rows are
tied, so the result is not a tie-breaking artifact.

## Headline result

| method | accuracy | weighted-F1 | macro-F1 |
|---|---:|---:|---:|
| AMB-DSGDN | 67.55 | 66.00 | 48.60 |
| DiGemo | 67.47 | 66.11 | 49.48 |
| **MV5 text-view majority** | **68.01** | **66.91** | **51.20** |

Differences from the stronger single model, DiGemo:

```text
accuracy   +0.54
weightedF1 +0.80
macro-F1   +1.72
```

Dialogue-group bootstrap intervals for `MV5 - DiGemo`:

| metric | 95% interval | median | fraction positive |
|---|---:|---:|---:|
| weighted-F1 | +0.049 to +1.580 | +0.793 | 0.981 |
| macro-F1 | +0.066 to +3.592 | +1.687 | 0.977 |
| accuracy | -0.168 to +1.265 | +0.537 | 0.925 |

Thus the defensible claim is **improved weighted-F1 and macro-F1**, not a
proven accuracy gain. Weighted-F1 is the primary MELD metric used throughout
this project, so this is still a useful positive result.

## Why this ensemble works when the earlier one did not

The original four members are redundant:

| pair | prediction agreement | error-overlap Jaccard |
|---|---:|---:|
| AMB / DiG | 0.909 | 0.814 |
| AMB / TXT | 0.909 | 0.841 |
| AMB / CAT | 0.924 | 0.853 |
| TXT / CAT | 0.938 | 0.883 |

By contrast, AMB's auxiliary text head is much less redundant:

| pair | prediction agreement | error-overlap Jaccard |
|---|---:|---:|
| AMB / A_t | 0.770 | 0.615 |
| DiG / A_t | 0.755 | 0.596 |
| TXT / A_t | 0.746 | 0.594 |

`A_t` is weak alone (60.73 accuracy) but diverse. In a majority vote,
diversity matters more than standalone strength.

`CAT` and `TXT` are near-duplicates. Keeping both gives the same evidence two
votes. The deduplicated MV5 removes `CAT`. The alternative deduplicated vote
that removes `TXT` instead also improves over the single models
(67.74/66.64/50.33), so the direction is not dependent on one exact member
set. The full six-member majority is also positive but weaker
(67.66/66.50/50.93).

This resolves the apparent contradiction with EXP-003:

- majority voting over the four **redundant fused/standalone** members does
  not help;
- majority voting over a **diversity-aware set of text-capable views** does
  help.

## Which utterances fail?

Across the four primary members (`AMB`, `DiG`, `TXT`, `CAT`):

| number correct | utterances |
|---:|---:|
| 0 | 716 |
| 1 | 100 |
| 2 | 68 |
| 3 | 98 |
| 4 | 1,628 |

The hard core is therefore not small-member disagreement. It is 716 rows
where every primary expert is wrong. Of those rows, only about 18% are
neutral: the dominant failure is non-neutral emotion being absorbed into
neutral or another high-frequency emotion.

Top all-primary-wrong confusions include:

```text
joy      -> neutral    92
sadness  -> neutral    71
anger    -> neutral    70
neutral  -> joy        46
surprise -> neutral    42
neutral  -> anger      35
surprise -> anger      32
```

Failure increases with utterance length:

| words | MV5 accuracy | all-primary-wrong fraction |
|---|---:|---:|
| 1–2 | 0.759 | 0.203 |
| 3–5 | 0.710 | 0.247 |
| 6–10 | 0.665 | 0.290 |
| 11–20 | 0.626 | 0.327 |
| 21+ | 0.587 | 0.336 |

Representative hard rows are context-dependent, sarcastic, or
discourse-dependent rather than lexically explicit. Examples from the case
file include:

```text
"Push!"                              gold joy, predicted anger
"Car accident."                      gold sadness, predicted neutral
"Huh?"                               gold anger, predicted surprise
"Why do all your coffee mugs..."     gold surprise, predicted neutral
```

These cannot reliably be solved from the isolated lexical string; they need
speaker state, dialogue history, prosody, or visual evidence.

## Which failures does MV5 fix, and which does it create?

Against DiGemo:

```text
newly correct: 46
newly wrong:   32
net gain:      14 utterances
```

The newly correct rows are mostly non-neutral utterances that DiGemo pulled
toward neutral or another emotion:

```text
joy      neutral   -> joy       12
surprise neutral   -> surprise  5
anger    joy       -> anger     5
surprise anger     -> surprise  4
```

Typical rescues:

```text
"It kicked! I think the baby kicked!"       neutral/joy error -> surprise
"Oh, how bad is it?"                        neutral error     -> sadness
"I mean there's no way Joey's gonna..."     neutral error     -> fear
"I wanna see what's in your hand..."        neutral error     -> disgust
```

The cost is overcalling some neutral or ambiguous utterances as non-neutral:

```text
neutral correct -> joy       8
neutral correct -> surprise  6
neutral correct -> anger     4
```

This is the operating trade-off: the diverse text heads reduce neutral
collapse, improving macro-F1 and weighted-F1, but they also introduce some
false positive emotion detections. That is why macro-F1 improves much more
than accuracy.

## Can audio/visual experts rescue the remaining low-consensus rows?

They cannot, at least not with the current feature quality.

The test was deliberately favorable to the weak modalities:

1. use MV5 normally;
2. only when MV5 is low-consensus (at most 3/5 votes), consult `D_a`, `D_v`,
   and `E_a`;
3. override only if at least 2-of-3 or 3-of-3 weak experts agree on the same
   non-neutral class.

Results:

| weak rescue rule | overrides | rescued | broken |
|---|---:|---:|---:|
| 2-of-3 weak agreement | 79 | 15 | 20 |
| 3-of-3 weak agreement | 29 | 6 | 6 |

This is the key reverse-engineering result for modality ensembling:

> The weak modalities do contain some complementary evidence, but their
> agreement is not precise enough to compensate for the cases they corrupt.

So the current positive ensemble is a **text-view diversity ensemble**, not a
successful audio/visual ensemble.

## Vote reliability

MV5 agreement is informative but not sufficient:

| votes for winner | rows | accuracy |
|---:|---:|---:|
| 2/5 | 36 | 27.78 |
| 3/5 | 222 | 44.14 |
| 4/5 | 548 | 53.29 |
| 5/5 | 1,804 | 76.22 |

Low-consensus rows are indeed much harder. However, 51.4% of all remaining
errors still occur on unanimous 5/5 predictions, so agreement cannot be used
as a perfect correctness detector.

## Final-epoch robustness

The main table uses the same best-epoch probability artifacts as EXP-002. To
check that the result is not purely an epoch-selection artifact, the same MV5
rule was evaluated at the final training epochs:

| method | accuracy | weighted-F1 | macro-F1 |
|---|---:|---:|---:|
| AMB final epoch | 66.97 | 65.64 | 48.22 |
| DiGemo final epoch | 66.48 | 65.15 | 47.21 |
| MV5 final epoch | **67.09** | **66.10** | **50.01** |

The direction survives, although the absolute gain is smaller.

## Interpretation for the thesis

The positive contribution is not “multimodal ensembling works.” The evidence
says something more specific and more defensible:

> Benchmark-strong multimodal ERC models contain redundant text-dominated
> decision paths. Exploiting diversity among those text-capable paths through
> a simple majority vote improves MELD weighted-F1 and macro-F1 without
> training a combiner. In contrast, audio/visual experts remain too unreliable
> to rescue low-consensus failures, even under conservative agreement rules.

This connects the ensemble result directly to the broader thesis: the model
is not benefiting from rich multimodal complementarity; it is benefiting from
multiple partially different text views.

## Artifacts

| artifact | meaning |
|---|---|
| `code/reverse_engineer_ensemble.py` | reproducible analysis script |
| `results/ensemble_metrics.csv` | all member and ensemble metrics |
| `results/RESULTS.md` | generated numeric report |
| `results/reverse_engineering_cases.csv` | per-utterance success/failure cases |
| `results/textview_redundancy.csv` | pairwise prediction/error redundancy |
| `results/length_failure_analysis.csv` | accuracy/failure by utterance length |
| `results/bootstrap_dialogue.csv` | dialogue-group bootstrap intervals |
| `results/weak_modality_rescue.csv` | weak audio/visual rescue tests |
| `results/vote_reliability.csv` | vote-count reliability table |
| `results/summary.json` | machine-readable headline summary |

## Caveats

1. **Not a fully independent validation protocol.** AMB/DiGemo probability
   artifacts are the best-epoch artifacts used for reproduction. Final-epoch
   checks mitigate but do not eliminate this concern.
2. **Member-set selection is analysis-driven.** The result is supported by
   all-six and both deduplicated variants, but it still needs confirmation on
   a second dataset or properly cross-fitted upstream models before being
   claimed as a general method.
3. **Accuracy gain is not statistically secure.** The bootstrap supports the
   weighted-F1/macro-F1 gain; accuracy intervals include zero.
4. **This is not evidence of useful audio/visual fusion.** The successful
   members are all text-capable. The weak-modality rescue test remains
   negative.
5. **No learned combiner.** This is intentional: EXP-003 showed that learned
   gates overfit. MV5's value is simplicity and auditability.
