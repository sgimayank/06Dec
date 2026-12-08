"""exp2 runner: AMB-DSGDN on MELD, fully instrumented.

The author's train.py / model.py / dataloader.py are imported and called
unmodified. Instrumentation is by instance hooks only:

  * model.forward is wrapped to keep the per-batch softmax probabilities and the
    three unimodal heads (text, audio, visual)
  * optimizer.step is wrapped to record the pre-step gradient norm

Config is run_meld.sh verbatim. Everything is written into --outdir.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

import exp2_lib as L

MODALITIES = ["text", "audio", "visual"]


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, help="AMB-DSGDN checkout")
    p.add_argument("--data", required=True, help="MELD multimodal pickle")
    p.add_argument("--outdir", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--windows", type=int, default=6)
    p.add_argument("--lr", type=float, default=0.00005)
    p.add_argument("--l2", type=float, default=0.000075)
    p.add_argument("--dropout", type=float, default=0.11)
    p.add_argument("--hidden-dim", type=int, default=512)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--q-base", type=float, default=0.2)
    p.add_argument("--lam", type=float, default=0.9)
    p.add_argument("--p-exe", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=2094)
    return p.parse_args()


def build(args):
    import torch
    import torch.optim as optim
    import train as T
    from model import Transformer_Based_Model, MaskedNLLLoss

    T.cuda = torch.cuda.is_available()
    T.seed_everything()
    model = Transformer_Based_Model(
        "MELD", 1024, 342, 300, args.n_head,
        n_classes=7, hidden_dim=args.hidden_dim, n_speakers=9,
        dropout=args.dropout, use_adam_drop=True,
        q_base=args.q_base, lam=args.lam, p_exe=args.p_exe)
    if T.cuda:
        model.cuda()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2)
    loss_function = MaskedNLLLoss()
    train_loader, _valid, test_loader = T.get_MELD_loaders(
        valid=0.0, batch_size=args.batch_size, num_workers=0,
        windows=args.windows)
    testset = T.MELDDataset("data/meld_multimodal_features.pkl",
                            windows=args.windows, train=False)
    return T, model, optimizer, loss_function, train_loader, test_loader, testset


def install_hooks(model, optimizer):
    """Wrap forward + step. Returns (capture, grad_norms) live lists.

    Label/mask are not captured here: the author's eval call passes label=None,
    so alignment for the test pass comes from the labels and masks that
    train_or_eval_model already returns.
    """
    import math

    capture, grad_norms = [], []
    orig_forward = model.forward
    orig_step = optimizer.step

    def forward_hook(textf, visuf, acouf, umask, qmask, lengths,
                     self_adj, cross_adj, sem_adj, label=None, warm_up=1):
        out = orig_forward(textf, visuf, acouf, umask, qmask, lengths,
                           self_adj, cross_adj, sem_adj,
                           label=label, warm_up=warm_up)
        if not model.training:
            log_prob, _all_log_prob, all_prob, _final, update_flag = out
            capture.append({
                "prob": all_prob.detach().float().cpu().numpy(),
                "mod_prob": [m.detach().float().exp().cpu().numpy()
                             for m in log_prob],
                "umask": umask.detach().cpu().numpy(),
                "keep": update_flag.detach().float().cpu().numpy(),
            })
        return out

    def step_hook(*a, **kw):
        sq = 0.0
        for p in model.parameters():
            if p.grad is not None:
                sq += float(p.grad.detach().pow(2).sum())
        grad_norms.append(math.sqrt(sq))
        return orig_step(*a, **kw)

    model.forward = forward_hook
    optimizer.step = step_hook
    return capture, grad_norms


def main():
    args = parse()
    started, t_start = L.utc_now(), time.time()
    os.makedirs(args.outdir, exist_ok=True)
    os.chdir(args.repo)
    sys.path.insert(0, args.repo)
    print(f"repo={args.repo} epochs={args.epochs} seed={args.seed}")

    (T, model, optimizer, loss_function,
     train_loader, test_loader, testset) = build(args)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"total parameters: {n_params}")
    print(f"test dialogues={len(testset.keys)}")

    capture, grad_norms = install_hooks(model, optimizer)
    epochs, per_class_rows, snapshots = [], [], []

    for e in range(args.epochs):
        grad_norms.clear()
        t0 = time.time()
        tr = T.train_or_eval_model(model, loss_function, train_loader, e,
                                   optimizer, True, dataset="MELD",
                                   warm_up_epochs=0)
        train_secs = time.time() - t0
        grads = list(grad_norms)

        capture.clear()
        t1 = time.time()
        te = T.train_or_eval_model(model, loss_function, test_loader, e,
                                   train=False, dataset="MELD", warm_up_epochs=0)
        test_secs = time.time() - t1
        # (loss, acc, labels, preds, masks, fscore, ..., ..., ..., ..., peak_mb)
        test_loss, test_acc, lab, pred_auth, mask, test_wf1 = (te[0], te[1], te[2],
                                                              te[3], te[4], te[5])
        peak_mb = te[10]

        probs = np.concatenate([c["prob"].reshape(-1, 7) for c in capture])
        umask = np.concatenate([c["umask"].reshape(-1) for c in capture])
        if len(probs) != len(lab):
            raise RuntimeError(f"row count {len(probs)} != labels {len(lab)}")
        keep = np.asarray(mask).reshape(-1) == 1
        probs, y = probs[keep], np.asarray(lab).reshape(-1)[keep].astype(int)
        pred = probs.argmax(axis=1)
        if float((pred == np.asarray(pred_auth).reshape(-1)[keep]).mean()) < 1.0:
            raise RuntimeError(f"epoch {e + 1}: probs argmax != author predictions")
        mods = {name: np.concatenate(
            [c["mod_prob"][i].reshape(-1, 7) for c in capture])[keep]
            for i, name in enumerate(MODALITIES)}
        keepflags = np.concatenate([c["keep"].reshape(-1) for c in capture])

        mb = L.metrics_block(y, pred, probs)
        if abs(mb["acc"] - test_acc) > 0.02 or abs(mb["wf1"] - test_wf1) > 0.02:
            raise RuntimeError(
                f"epoch {e + 1}: metric mismatch ours acc={mb['acc']} "
                f"wf1={mb['wf1']} vs author acc={test_acc} wf1={test_wf1}")

        row = {
            "epoch": e + 1, "lr": args.lr,
            "train_loss": tr[0], "train_acc": tr[1], "train_wf1": tr[5],
            "test_loss": test_loss, "test_acc": mb["acc"],
            "test_wf1": mb["wf1"], "test_macro_f1": mb["macro_f1"],
            "ece10": mb["ece10"], "brier": mb["brier"], "nll": mb["nll"],
            "mean_confidence": mb["mean_confidence"],
            "mean_entropy": mb["mean_entropy"],
            "epoch_secs": round(train_secs + test_secs, 2),
            "train_secs": round(train_secs, 2), "test_secs": round(test_secs, 2),
            "infer_ms_per_utt": round(test_secs * 1000.0 / max(1, len(y)), 4),
            "peak_vram_mb": peak_mb,
            "grad_norm_mean": float(np.mean(grads)) if grads else None,
            "grad_norm_max": float(np.max(grads)) if grads else None,
            "modality_kept_frac": float(keepflags.mean()) if len(keepflags) else None,
        }
        for name, arr in mods.items():
            row["acc_unimodal_" + name] = float((arr.argmax(1) == y).mean() * 100)
        epochs.append(row)
        for cls, d in mb["per_class"].items():
            per_class_rows.append({"epoch": e + 1, "emotion": cls, **d})
        snapshots.append({"epoch": e + 1, "probs": probs, "y": y, "pred": pred,
                          "mods": mods})

        print(f"epoch {e + 1:3d}/{args.epochs} train_loss={tr[0]:.4f} "
              f"test_wf1={mb['wf1']:.2f} macro={mb['macro_f1']:.2f} "
              f"ece={mb['ece10']:.4f} "
              f"t={row['epoch_secs']:.1f}s vram={peak_mb:.0f}MB", flush=True)

    finalize(args, started, t_start, T, epochs, per_class_rows, snapshots,
             testset, n_params)


def finalize(args, started, t_start, T, epochs, per_class_rows, snapshots,
             testset, n_params):
    best_i = int(np.argmax([r["test_wf1"] for r in epochs]))
    b = snapshots[best_i]
    mb = L.metrics_block(b["y"], b["pred"], b["probs"])
    best = {"epoch": b["epoch"], **{k: mb[k] for k in
                                    ("acc", "wf1", "macro_f1", "ece10", "brier",
                                     "nll", "mean_confidence", "mean_entropy")},
            "per_class": mb["per_class"]}

    utt = L.utterance_frame(testset.keys, testset.videoLabels,
                            testset.videoSentence, testset.videoSpeakers,
                            b["y"], b["pred"], b["probs"], extra_probs=b["mods"])
    spk = utt.groupby("speaker").agg(
        n=("correct", "size"), acc=("correct", "mean")).reset_index()

    meta = {
        "experiment": "AMB-DSGDN", "dataset": "MELD",
        "run_tag": os.path.basename(args.outdir.rstrip("/")),
        "started": L.iso(started), "finished": L.iso(L.utc_now()),
        "wall_secs": round(time.time() - t_start, 1),
        "env": L.runtime_env(), "args": vars(args), "n_params": n_params,
        "data": L.file_sig(args.data), "repo_head": L.git_head(args.repo),
        "runner": L.file_sig(os.path.abspath(__file__)),
        "best_epoch": b["epoch"],
        "instrumentation": "instance hooks on model.forward and optimizer.step; "
                           "author train.py/model.py/dataloader.py unmodified",
        "recorded": "per-epoch loss/acc/wf1/macro-f1/ECE/Brier/NLL, "
                    "per-class report, grad-norm mean+max, peak VRAM, timings, "
                    "modality-drop fraction, unimodal text/audio/visual accuracy, "
                    "per-utterance 7-way softmax for every epoch, best-epoch "
                    "predictions with dialogue/utterance/speaker/text alignment",
        "known_deviation": "valid pass skipped: run_meld.sh passes valid=0.0 so the "
                           "author's valid loader is empty",
    }
    npz = {"probs_by_epoch": np.stack([d["probs"] for d in snapshots]),
           "labels": b["y"], "preds": b["pred"],
           "epoch_ids": np.array([d["epoch"] for d in snapshots]),
           "best_epoch_index": np.array(best_i)}
    for name in MODALITIES:
        npz["probs_" + name] = np.stack([d["mods"][name] for d in snapshots])

    files = L.write_run(args.outdir, meta, epochs, per_class_rows, best, utt,
                        L.confusion(b["y"], b["pred"]),
                        L.gold_pred_pairs(b["y"], b["pred"]), spk, npz,
                        "", L.pip_freeze(sys.executable))
    print(f"\nbest epoch {best['epoch']}: wf1={best['wf1']:.2f} "
          f"macro={best['macro_f1']:.2f}")
    print(f"wrote {len(files)} artifacts to {args.outdir}")


if __name__ == "__main__":
    main()

