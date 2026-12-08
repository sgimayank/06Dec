#!/usr/bin/env python3
"""Reverse-engineer ensemble behaviour on MELD.

Inputs are the already verified probability artifacts from EXP-002 and EXP-003:
- exp2_meld/results/amb20/full/probs.npz
- exp2_meld/results/digemo50/full/probs.npz
- exp3_views/runs/cpu/test_probs.npz

The script writes metrics, bootstrap intervals, and per-utterance case files to
../results/. It does not train or tune a combiner.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = HERE.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)

NAMES = ["neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"]


def best_member(z: np.lib.npyio.NpzFile):
    i = int(z["best_epoch_index"])
    return z["probs_by_epoch"][i], {m: z[f"probs_{m}"][i] for m in ["text", "audio", "visual"]}


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        "acc": 100.0 * accuracy_score(y, pred),
        "wf1": 100.0 * f1_score(y, pred, average="weighted"),
        "macro_f1": 100.0 * f1_score(y, pred, average="macro"),
    }


def geometric_mean(probsets: list[np.ndarray]) -> np.ndarray:
    return np.exp(np.mean([np.log(np.clip(p, 1e-9, 1.0)) for p in probsets], axis=0))


def mean_probs(probsets: list[np.ndarray]) -> np.ndarray:
    return np.mean(probsets, axis=0)


def majority_vote(probsets: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Majority vote; exact ties are broken by the geometric-mean probability.

    Returns prediction, number of votes for the winner, member predictions, ties.
    """
    probs = np.stack(probsets)
    member_preds = probs.argmax(axis=2)
    geo = geometric_mean(probsets)
    out = np.zeros(probs.shape[1], dtype=np.int64)
    ties = 0
    for i in range(probs.shape[1]):
        counts = np.bincount(member_preds[:, i], minlength=7)
        winners = np.flatnonzero(counts == counts.max())
        if len(winners) == 1:
            out[i] = winners[0]
        else:
            ties += 1
            out[i] = winners[np.argmax(geo[i, winners])]
    votes = (member_preds == out[None, :]).sum(axis=0)
    return out, votes, member_preds, ties


def fast_f1(yy: np.ndarray, pp: np.ndarray, average: str) -> float:
    cm = np.bincount(yy * 7 + pp, minlength=49).reshape(7, 7)
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    predn = cm.sum(axis=0)
    precision = np.divide(tp, predn, out=np.zeros(7), where=predn > 0)
    recall = np.divide(tp, support, out=np.zeros(7), where=support > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(7),
        where=(precision + recall) > 0,
    )
    if average == "macro":
        return float(f1.mean())
    return float(np.sum(f1 * support) / len(yy))


def main() -> None:
    ambz = np.load(ROOT / "exp2_meld/results/amb20/full/probs.npz")
    digz = np.load(ROOT / "exp2_meld/results/digemo50/full/probs.npz")
    ez = np.load(ROOT / "exp3_views/runs/cpu/test_probs.npz")
    y = ez["labels"].astype(np.int64)

    amb, amb_mods = best_member(ambz)
    dig, dig_mods = best_member(digz)

    probs = {
        "AMB": amb,
        "DiG": dig,
        "TXT": ez["probs_text"],
        "CAT": ez["probs_concat"],
        "A_t": amb_mods["text"],
        "D_t": dig_mods["text"],
        "A_a": amb_mods["audio"],
        "A_v": amb_mods["visual"],
        "D_a": dig_mods["audio"],
        "D_v": dig_mods["visual"],
        "E_a": ez["probs_audio"],
        "E_v": ez["probs_visual"],
    }

    metric_rows = []
    for key in ["AMB", "DiG", "TXT", "CAT", "A_t", "D_t", "D_a", "D_v", "E_a", "E_v"]:
        m = metrics(y, probs[key].argmax(axis=1))
        metric_rows.append({"method": key, "kind": "member", **m})

    member_sets = {
        "fused4": ["AMB", "DiG", "TXT", "CAT"],
        "textview6": ["AMB", "DiG", "TXT", "CAT", "A_t", "D_t"],
        "MV5_dedup": ["AMB", "DiG", "TXT", "A_t", "D_t"],
        "MV5_alt_concat": ["AMB", "DiG", "CAT", "A_t", "D_t"],
        "internal4": ["AMB", "DiG", "A_t", "D_t"],
        "fused3": ["AMB", "DiG", "TXT"],
    }

    ensemble_preds: dict[str, np.ndarray] = {}
    vote_info: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    for name, keys in member_sets.items():
        sets = [probs[k] for k in keys]
        for rule, prob in [
            ("mean", mean_probs(sets)),
            ("geomean", geometric_mean(sets)),
        ]:
            pred = prob.argmax(axis=1)
            ensemble_preds[f"{name}_{rule}"] = pred
            metric_rows.append({"method": f"{name}_{rule}", "kind": "ensemble", **metrics(y, pred)})
        pred, votes, member_pred, ties = majority_vote(sets)
        ensemble_preds[f"{name}_majority"] = pred
        vote_info[name] = (votes, member_pred, ties)
        metric_rows.append({"method": f"{name}_majority", "kind": "ensemble", "ties": ties, **metrics(y, pred)})

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(OUT / "ensemble_metrics.csv", index=False, encoding="utf-8")

    mv5 = ensemble_preds["MV5_dedup_majority"]
    mv5_keys = member_sets["MV5_dedup"]
    mv5_votes, mv5_member_preds, mv5_ties = vote_info["MV5_dedup"]
    dig_pred = dig.argmax(axis=1)
    newly_correct = (mv5 == y) & (dig_pred != y)
    newly_wrong = (mv5 != y) & (dig_pred == y)

    # Failure-overlap analysis over the four primary fused/standalone experts.
    primary_keys = ["AMB", "DiG", "TXT", "CAT"]
    correct_matrix = np.stack([probs[k].argmax(axis=1) == y for k in primary_keys])
    correct_count = correct_matrix.sum(axis=0)
    correct_count_dist = {
        str(i): int((correct_count == i).sum()) for i in range(len(primary_keys) + 1)
    }

    # Redundancy diagnostics. A_t is intentionally retained despite lower
    # standalone accuracy because its errors are much less correlated with the
    # fused/standalone experts.
    textview_keys = ["AMB", "DiG", "TXT", "CAT", "A_t", "D_t"]
    redundancy_rows = []
    for left_i, left in enumerate(textview_keys):
        left_pred = probs[left].argmax(axis=1)
        left_err = left_pred != y
        for right in textview_keys[left_i + 1 :]:
            right_pred = probs[right].argmax(axis=1)
            right_err = right_pred != y
            redundancy_rows.append(
                {
                    "left": left,
                    "right": right,
                    "prediction_agreement": float((left_pred == right_pred).mean()),
                    "error_jaccard": float((left_err & right_err).sum() / (left_err | right_err).sum()),
                }
            )
    redundancy_df = pd.DataFrame(redundancy_rows)
    redundancy_df.to_csv(OUT / "textview_redundancy.csv", index=False, encoding="utf-8")

    # Dialogue-group bootstrap for MV5 versus each strong single model.
    meta = pd.read_csv(ROOT / "exp2_meld/results/amb20/full/utterances_best.csv")
    dialogue = meta["dialogue"].to_numpy()
    unique_dialogues = np.unique(dialogue)
    groups = [np.where(dialogue == d)[0] for d in unique_dialogues]
    rng = np.random.default_rng(0)
    n_boot = 3000
    boot_rows = []
    for compare_name, compare_pred in [("DiG", dig_pred), ("AMB", amb.argmax(axis=1))]:
        stats = []
        for _ in range(n_boot):
            idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
            yy = y[idx]
            stats.append(
                [
                    fast_f1(yy, mv5[idx], "weighted") - fast_f1(yy, compare_pred[idx], "weighted"),
                    fast_f1(yy, mv5[idx], "macro") - fast_f1(yy, compare_pred[idx], "macro"),
                    np.mean(mv5[idx] == yy) - np.mean(compare_pred[idx] == yy),
                ]
            )
        stats = 100.0 * np.asarray(stats)
        for j, metric_name in enumerate(["wf1", "macro_f1", "acc"]):
            boot_rows.append(
                {
                    "comparison": f"MV5_minus_{compare_name}",
                    "metric": metric_name,
                    "q2.5": float(np.percentile(stats[:, j], 2.5)),
                    "median": float(np.percentile(stats[:, j], 50)),
                    "q97.5": float(np.percentile(stats[:, j], 97.5)),
                    "frac_positive": float((stats[:, j] > 0).mean()),
                }
            )
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(OUT / "bootstrap_dialogue.csv", index=False, encoding="utf-8")

    # Weak-modality rescue test: consult audio/visual experts only when the
    # text-view majority is low-consensus, then require weak-expert agreement.
    weak_keys = ["D_a", "D_v", "E_a"]
    weak_preds = np.stack([probs[k].argmax(axis=1) for k in weak_keys])
    weak_cls = np.zeros(len(y), dtype=np.int64)
    weak_agree2 = np.zeros(len(y), dtype=bool)
    weak_agree3 = np.zeros(len(y), dtype=bool)
    for cls in range(1, 7):
        cnt = (weak_preds == cls).sum(axis=0)
        m2 = cnt >= 2
        m3 = cnt >= 3
        weak_agree2 |= m2
        weak_agree3 |= m3
        weak_cls[m2] = cls
    low_consensus = mv5_votes <= 3
    weak_rows = []
    for need, agree in [(2, weak_agree2), (3, weak_agree3)]:
        pred = mv5.copy()
        use = low_consensus & agree
        pred[use] = weak_cls[use]
        weak_rows.append(
            {
                "rule": f"low_consensus_{need}_of_3_weak_agree",
                "overrides": int(use.sum()),
                "rescued": int(((pred == y) & (mv5 != y)).sum()),
                "broken": int(((pred != y) & (mv5 == y)).sum()),
                **metrics(y, pred),
            }
        )
    weak_df = pd.DataFrame(weak_rows)
    weak_df.to_csv(OUT / "weak_modality_rescue.csv", index=False, encoding="utf-8")

    # Per-utterance case file with safe UTF-8 output.
    geo5 = geometric_mean([probs[k] for k in mv5_keys])
    lengths = meta["text"].astype(str).str.split().str.len()
    rows = []
    all_primary_wrong = correct_count == 0
    for i in range(len(y)):
        case_type = "other"
        if newly_correct[i]:
            case_type = "newly_correct_by_MV5"
        elif newly_wrong[i]:
            case_type = "newly_wrong_by_MV5"
        elif all_primary_wrong[i]:
            case_type = "all_primary_wrong"
        if case_type != "other":
            rows.append(
                {
                    "type": case_type,
                    "idx": i,
                    "dialogue": int(meta.iloc[i]["dialogue"]),
                    "utt_index": int(meta.iloc[i]["utt_index"]),
                    "speaker": meta.iloc[i]["speaker"],
                    "text": meta.iloc[i]["text"],
                    "gold": NAMES[y[i]],
                    "dig_pred": NAMES[dig_pred[i]],
                    "mv5_pred": NAMES[mv5[i]],
                    "mv5_votes": int(mv5_votes[i]),
                    "mv5_conf": float(geo5[i].max()),
                    "len_words": int(lengths.iloc[i]),
                }
            )
    cases_df = pd.DataFrame(rows)
    cases_df.to_csv(OUT / "reverse_engineering_cases.csv", index=False, encoding="utf-8")

    # Utterance-length failure analysis.
    length_bin = pd.cut(lengths, [0, 2, 5, 10, 20, 1000], labels=["1-2", "3-5", "6-10", "11-20", "21+"])
    length_rows = []
    for bin_name, idx in pd.Series(np.arange(len(y))).groupby(length_bin, observed=True):
        ii = idx.to_numpy()
        row = {"length_bin": str(bin_name), "n": int(len(ii)), "mv5_acc": float((mv5[ii] == y[ii]).mean())}
        for key in primary_keys:
            row[f"{key}_acc"] = float((probs[key].argmax(axis=1)[ii] == y[ii]).mean())
        row["all_primary_wrong_frac"] = float((correct_count[ii] == 0).mean())
        row["neutral_frac"] = float((y[ii] == 0).mean())
        length_rows.append(row)
    length_df = pd.DataFrame(length_rows)
    length_df.to_csv(OUT / "length_failure_analysis.csv", index=False, encoding="utf-8")

    # Error-pair tables.
    remaining_pairs = pd.Series(
        [(NAMES[y[i]], NAMES[mv5[i]]) for i in np.where(mv5 != y)[0]]
    ).value_counts()
    allwrong_pairs = pd.Series(
        [(NAMES[y[i]], NAMES[mv5[i]]) for i in np.where(all_primary_wrong)[0]]
    ).value_counts()

    # Final-epoch robustness check.
    amb_final = ambz["probs_by_epoch"][-1]
    dig_final = digz["probs_by_epoch"][-1]
    final_sets = [
        amb_final,
        dig_final,
        ez["probs_text"],
        ambz["probs_text"][-1],
        digz["probs_text"][-1],
    ]
    final_mv5, _, _, _ = majority_vote(final_sets)
    final_metrics = {
        "AMB_final": metrics(y, amb_final.argmax(axis=1)),
        "DiG_final": metrics(y, dig_final.argmax(axis=1)),
        "MV5_final": metrics(y, final_mv5),
    }

    # Vote reliability.
    vote_rows = []
    for v in sorted(np.unique(mv5_votes)):
        mask = mv5_votes == v
        vote_rows.append(
            {
                "votes": int(v),
                "n": int(mask.sum()),
                "acc": 100.0 * accuracy_score(y[mask], mv5[mask]),
                "share_of_errors": 100.0 * ((mv5[mask] != y[mask]).sum() / (mv5 != y).sum()),
            }
        )
    vote_df = pd.DataFrame(vote_rows)
    vote_df.to_csv(OUT / "vote_reliability.csv", index=False, encoding="utf-8")

    summary = {
        "mv5_metrics": metrics(y, mv5),
        "dig_metrics": metrics(y, dig_pred),
        "amb_metrics": metrics(y, amb.argmax(axis=1)),
        "newly_correct_vs_dig": int(newly_correct.sum()),
        "newly_wrong_vs_dig": int(newly_wrong.sum()),
        "correct_count_distribution_primary4": correct_count_dist,
        "mv5_ties": int(mv5_ties),
        "final_epoch_metrics": final_metrics,
        "bootstrap": boot_rows,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Concise markdown report. The README contains the interpretation; this file
    # is the reproducible numeric snapshot generated by the script.
    def fmt(row):
        return f"{row['acc']:.2f}/{row['wf1']:.2f}/{row['macro_f1']:.2f}"

    mv5_m = metrics(y, mv5)
    dig_m = metrics(y, dig_pred)
    amb_m = metrics(y, amb.argmax(axis=1))
    report = []
    report.append("# EXP-008 generated results\n")
    report.append("Metrics are acc/wF1/macro-F1 on the aligned 2,610-row MELD test set.\n")
    report.append("## Main comparison\n")
    report.append("| method | acc | wF1 | macro-F1 |\n|---|---:|---:|---:|\n")
    for label, m in [("AMB-DSGDN", amb_m), ("DiGemo", dig_m), ("MV5 text-view majority", mv5_m)]:
        report.append(f"| {label} | {m['acc']:.2f} | {m['wf1']:.2f} | {m['macro_f1']:.2f} |\n")
    report.append("\n## Transition against DiGemo\n")
    report.append(f"- newly correct: {int(newly_correct.sum())}\n")
    report.append(f"- newly wrong: {int(newly_wrong.sum())}\n")
    report.append(f"- net correct utterances: {int(newly_correct.sum() - newly_wrong.sum())}\n")
    report.append("\n## Correct-count distribution over AMB/DiG/TXT/CAT\n")
    report.append(json.dumps(correct_count_dist, indent=2) + "\n")
    report.append("\n## Text-view redundancy\n")
    report.append(redundancy_df.round(3).to_markdown(index=False) + "\n")
    report.append("\n## Length failure analysis\n")
    report.append(length_df.round(3).to_markdown(index=False) + "\n")
    report.append("\n## Dialogue bootstrap, MV5 minus comparator\n")
    report.append(boot_df.round(3).to_markdown(index=False) + "\n")
    report.append("\n## Weak-modality rescue\n")
    report.append(weak_df.round(3).to_markdown(index=False) + "\n")
    report.append("\n## Vote reliability\n")
    report.append(vote_df.round(3).to_markdown(index=False) + "\n")
    report.append("\n## Top remaining MV5 confusions\n")
    report.append(remaining_pairs.head(15).to_frame("count").to_markdown() + "\n")
    report.append("\n## Top all-primary-wrong confusions\n")
    report.append(allwrong_pairs.head(15).to_frame("count").to_markdown() + "\n")
    report.append("\n## Final-epoch robustness\n")
    for k, m in final_metrics.items():
        report.append(f"- {k}: {fmt(m)}\n")
    (OUT / "RESULTS.md").write_text("".join(report), encoding="utf-8")

    print(json.dumps({"out": str(OUT), "mv5": mv5_m, "ties": mv5_ties}, indent=2))


if __name__ == "__main__":
    main()
