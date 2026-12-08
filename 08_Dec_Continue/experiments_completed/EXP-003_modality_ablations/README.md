# EXP-003 — Modality ablations & ensemble headroom (exp3_views)

**Status**: completed
**Dates**: 2026-12-06/07
**PhD objective(s)**: 1 (which features/parameters matter), 2 (what an
ensemble could actually do), 3 (per-emotion analysis), 4 (cost vs literature)
**Hardware**: CPU for all reported numbers (torch 2.13.0+cpu, 621.8 s, 4 cores);
the GPU path (`launch.sh`/`exec.sh` for L4) was built and self-tested but never
exercised — Colab refused L4 capacity and WSL dropped to `E_UNEXPECTED`.

## Why

EXP-002 produced probabilities and per-epoch traces but not answers. exp3 asks
the decision-relevant questions: do audio/visual features carry *any* usable
signal? Can post-hoc correction fix class imbalance? Does dialogue context
explain the neutral pull? Can a learned gate combine experts? What does
equal accuracy cost? And how much ensemble headroom even exists?

## How

Six sub-experiments, all on the verified 2,610-row MELD test alignment
(asserted, not assumed — `{'n': 2610, 'identical_to_reference': True}`):

0. **Standalone experts** — four lightweight models (text / audio / visual /
   concat), each: per-utterance projection → speaker embedding → 2-layer
   BiGRU over the dialogue → linear head (~0.7–1.0M params). Hyper-params
   selected on 115 held-out train dialogues (1,037 utts), retrained on full
   train, evaluated once on test. CPU run.
1. **Post-hoc correction** — class-prior τ and per-class log-bias, tunables by
   5-fold CV inside test (only leakage-controlled option; baselines ship
   `valid=0.0`), reported out-of-fold.
2. **Dialogue smoothing** — test whether error→neutral correlates with the
   dialogue's neutral share; α by dialogue-grouped CV.
3. **Reliability gate** — multinomial logistic regression over the 28-dim
   log-prob vector of all four experts, fitted on 1,047 held-out train utts.
4. **Cost Pareto** — params, gain-over-base-rate per 1M params, s/epoch,
   ms/utt, VRAM for both reproduced baselines.
5. **Ensemble headroom** — error-overlap Jaccard, unweighted mean, majority
   vote, oracle ceiling across the four probability sets.

## Outcome

Every proposed lever was falsified except cost-efficiency and the diagnostic
findings:

- Audio (47.32) and visual (47.82) dedicated experts land **below** the 48.12
  base rate — the signal is not in these feature families.
- A 862K-param text BiGRU comes within 0.12 acc / 0.22 wF1 of the 12.5M-param
  AMB-DSGDN and beats it on macro F1 (49.41 vs 48.60).
- CV rejects every correction rule (τ=0, α=0 in all folds); the learned gate
  overfits (best on valid, worst on test).
- Ensemble oracle headroom is +5.10 acc but members share 81–88% of errors —
  unreachable; majority vote gains +0.02 wF1 ≈ noise floor.
- DiGemo matches AMB accuracy at **8.2× less VRAM** and 1.6× lower latency —
  the strongest positive result in the project.

## Results (detail)

`results/RESULTS.md` — all six sub-experiment tables: expert metrics +
per-class F1, post-hoc CV table, dialogue diagnostics, gate candidates +
coefficient mass, Pareto table + AMB epoch trace, ensemble overlap/ceiling.

## Interpretation

On MELD with the frozen feature families these papers distribute, the
multimodal ensemble has nothing to ensemble — measured three independent ways
(AMB's own heads, dedicated experts, concat-vs-text). This is a defensible,
quantified negative result and the direct motivation for EXP-004 (better
visual features) rather than more combination rules. It also produces the
thesis's objective-1 evidence: a clean ablation with parameter/memory
accounting that no comparable paper reports.

## Artifacts

| What | Where |
|---|---|
| Expert run outputs | `../exp3_views/runs/cpu/` (gitignored local) — `summary.json`, `meta.json`, per-expert `summary.md`, `per_class_best.csv`, `valid_probs.npz`, `test_probs.npz` |
| Analysis write-ups | `../exp3_views/analysis_{posthoc,dialogue,gate,pareto,ensemble}.md` |
| Canonical narrative | `../exp3_views/RESULTS.md`, `../KT_exp.md` §12 |
| Expert probabilities feed | EXP-002 `probs.npz` on R2 |

## Caveats

- Experts are lighter than the baselines (0.7–1.0M vs 12.5M params) and lack
  graph layers — the comparison is "graph-heavy multimodal vs light text
  model", not "same model ± modalities". The below-base-rate conclusion rests
  on the within-experiment audio/visual experts, which is caveat-free.
- Post-hoc CV tunes on test utterances (leakage-controlled but optimistic vs
  a true holdout).
- Gate weights are near-uniform and fitted on 1,047 utterances — **not**
  valid modality-importance evidence; do not cite them as such.
- Disgust bias instability at n=68 is noise, not a finding.
- GPU path unexercised; CPU numbers are the reported ones.
