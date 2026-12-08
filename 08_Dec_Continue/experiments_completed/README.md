# Experiments — completed index

Every finished experiment, newest understanding first. Each folder is
self-contained: `README.md` = why/how/outcome/interpretation,
`results/RESULTS.md` = detailed tables, `code/SOURCES.md` = pointers to the
runnable originals (code is never duplicated here — originals stay in the
parent workspace and on GitHub `sgimayank/06Dec` / the baseline repos).

| ID | Experiment | Headline result | Dates |
|---|---|---|---|
| EXP-000 | Infrastructure & data staging (R2, Colab provisioning) | 6 pickles / 1.12 GB on R2, sha256+provenance verified; L4/T4 provisioning validated | 2026-12-06 |
| EXP-001 | Baseline smoke tests (exp1, 2 epochs, MELD) | AMB-DSGDN PASS (ep2 wF1 62.47 vs published-trajectory 62.44); DiGemo PASS (pipeline only); EvoGraph-Former blocked | 2026-12-06 |
| EXP-002 | Full instrumented reproductions (exp2) | AMB-DSGDN 67.55 acc / **66.00 wF1** (ep19) vs 66.06 pub; DiGemo 67.47 / **66.11 wF1** (ep37, seed 260) vs 65.92±0.29 pub | 2026-12-06 |
| EXP-003 | Modality ablations & ensemble headroom (exp3, 6 sub-experiments) | Audio+visual experts **below** 48.12 base rate; text BiGRU ≈ 12.5M graph models at 14.5× fewer params; all combination rules falsified; DiGemo 8.2× cheaper VRAM at equal accuracy | 2026-12-06/07 |
| EXP-004 | SWE corrected-speaker visual pipeline | 13,625 realigned videos → 135,932 crops → 4 verified R2 archives (faces 2.14 GB, hsemotion 0.95 GB, holistic 852,398,080 B, faceexpr 807,464,960 B) | 2026-12-06/07 |
| EXP-005 | MiniRocket probe of corrected facial blendshapes | Weak positive visual signal: resized/no-padding dev acc **43.65±0.54** vs 41.58 matched majority, but narrow anger/joy-only detection and heavy coverage/speaker-leakage caveats | 2026-12-08 |
| EXP-006 | Neutral/non-neutral visual gate & cascade | Binary gate ROC-AUC **0.626±0.008**, within-speaker AUC ~0.64; actual cascade trades accuracy for wF1/macro-F1, oracle ceiling shows large upside if segment-level gating improves | 2026-12-08 |
| EXP-007 | Weakly supervised 4-frame-window MIL gate | Initial window-MIL nearly matches MiniRocket gate (AUC **0.613**) and yields sparse local evidence, but does not beat it; deep model overfits quickly and uncalibrated soft cascade collapses neutral | 2026-12-08 |
| EXP-008 | Reverse-engineered text-view majority ensemble | Diversity-aware 5-member majority vote reaches **68.01 acc / 66.91 wF1 / 51.20 macro-F1** vs best single 67.47/66.11/49.48; bootstrap supports wF1+macro gain, while weak audio/visual rescue remains negative | 2026-12-08 |

## The one-paragraph summary of everything measured

Two SOTA MELD baselines reproduce faithfully. Their multimodal machinery adds
almost nothing measurable over text+dialogue context on the distributed
frozen features — dedicated audio/visual models score below the majority
class, the fusion gain is ~0.2 wF1 for 14.5× the parameters, and learned or
continuous combination rules were rejected because the fused members share
81–88% of their errors. EXP-008 refines rather than reverses that conclusion:
simple voting over redundant fused experts still fails, but a diversity-aware
majority vote including auxiliary text heads improves weighted-F1/macro-F1.
This is text-view ensembling, not evidence of successful audio/visual fusion.
The constructive visual output remains the complete verified corrected-speaker
feature set for MELD (EXP-004).

## Reading path by question

- "Did the baselines reproduce?" → EXP-002 `results/RESULTS.md`
- "Why not just ensemble them?" → EXP-003 `results/RESULTS.md` §ensemble
- "Which features matter / what does it cost?" → EXP-003 `results/RESULTS.md` §pareto + EXP-002 unimodal heads
- "Where is the data for the next experiment?" → `../cloud/R2_ARTIFACTS.md` + EXP-004
- "What's left to do?" → `../experiments_ongoing/README.md`
