"""exp2 runner: DiGemo on MELD, fully instrumented, author path preserved.

The author's model.py / dataloader.py / trainer.py are imported unmodified and
the run keeps their DDP + DistributedSampler + AdamW structure (a
single-process nccl group, exactly what `mp.spawn(nprocs=1)` produces). run.py
itself cannot be imported because it parses argv at module scope, so its
wiring is reproduced here line for line.

Instrumentation is by class-level hooks only:
  * DiGemo.forward keeps the fused 7-way softmax and the three unimodal logits
  * optimizer.step records the pre-step gradient norm
"""

import argparse
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

import exp2_lib as L

MODALITIES = ["text", "audio", "visual"]


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, help="DiGemo checkout")
    p.add_argument("--data", required=True, help="MELD multi-feature pickle")
    p.add_argument("--outdir", required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--seeds", default="260",
                   help="comma-separated; upstream run.py uses ten")
    p.add_argument("--batch-size", type=int, default=16)
    # DiGemo MELD recipe, from the repo README / run.py example
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--l2", type=float, default=1e-5)
    p.add_argument("--hidden-dim", type=int, default=512)
    p.add_argument("--win", type=int, nargs=2, default=[4, 4])
    p.add_argument("--heter-n-layers", type=int, nargs=3, default=[2, 2, 2])
    p.add_argument("--dropout-1", type=float, default=0.2)
    p.add_argument("--dropout-2", type=float, default=0.3)
    p.add_argument("--gammas", type=float, nargs=3, default=[1.0, 0.2, 1.0])
    p.add_argument("--num-heads", type=int, default=32)
    p.add_argument("--temp", type=float, default=10.0)
    p.add_argument("--port", default="1530")
    return p.parse_args()


def author_args(ns):
    """The attribute set DiGemo.__init__ and the trainer read."""
    return SimpleNamespace(
        no_cuda=not ns["cuda"], win=ns["win"], modals="tva",
        fusion_method="gated", no_residual=False, no_graph=False, no_intra=False,
        hidden_dim=ns["hidden_dim"], num_heads=ns["num_heads"],
        dropout_1=ns["dropout_1"], dropout_2=ns["dropout_2"],
        heter_n_layers=ns["heter_n_layers"], lr=ns["lr"], l2=ns["l2"],
        batch_size=ns["batch_size"], dataset="MELD", gpu="0", temp=ns["temp"],
        loss_type="distil", gammas=ns["gammas"],
    )


def build(args):
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler
    import dataloader as DL
    from model import DiGemo

    cuda = torch.cuda.is_available()
    torch.cuda.set_device(0)
    os.environ["MASTER_ADDR"] = "localhost"      # run.py sets these two as well
    os.environ["MASTER_PORT"] = str(args.port)
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    dist.init_process_group(backend="nccl", init_method="env://")

    trainset = DL.MELDDataset_BERT(args.data)
    testset = DL.MELDDataset_BERT(args.data, train=False)
    size = len(trainset)
    idx = list(range(size))
    split = int(0.1 * size)                      # run.py valid_ratio = 0.1
    train_sampler = DistributedSampler(idx[split:])
    valid_sampler = DistributedSampler(idx[:split])

    def loader(ds, sampler=None):
        return DataLoader(ds, batch_size=args.batch_size, sampler=sampler,
                          collate_fn=ds.collate_fn, num_workers=0,
                          pin_memory=False)

    return {
        "cuda": cuda, "torch": torch, "nn": nn, "optim": optim, "dist": dist,
        "DDP": DDP, "DiGemo": DiGemo,
        "train_loader": loader(trainset, train_sampler),
        "valid_loader": loader(trainset, valid_sampler),
        "test_loader": loader(testset),
        "testset": testset, "trainset": trainset,
        "train_sampler": train_sampler, "valid_sampler": valid_sampler,
    }


def install_hooks(DiGemo):
    """Class-level hook so it also fires through the DDP wrapper."""
    capture = []
    orig = DiGemo.forward

    def forward_hook(self, feature_t, feature_v, feature_a, umask, qmask, dia_lengths):
        out = orig(self, feature_t, feature_v, feature_a, umask, qmask, dia_lengths)
        if not self.training:
            fused_logit, t_logit, v_logit, a_logit = out[0], out[1], out[2], out[3]
            capture.append({
                "fused": fused_logit.detach().float().cpu().numpy(),
                "t": t_logit.detach().float().cpu().numpy(),
                "v": v_logit.detach().float().cpu().numpy(),
                "a": a_logit.detach().float().cpu().numpy(),
            })
        return out

    DiGemo.forward = forward_hook
    return capture


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def run_seed(seed, args, ctx, capture, trainer):
    torch, nn, optim = ctx["torch"], ctx["nn"], ctx["optim"]
    A = author_args({"cuda": ctx["cuda"], "win": args.win,
                     "hidden_dim": args.hidden_dim, "num_heads": args.num_heads,
                     "dropout_1": args.dropout_1, "dropout_2": args.dropout_2,
                     "heter_n_layers": args.heter_n_layers, "lr": args.lr,
                     "l2": args.l2, "batch_size": args.batch_size,
                     "temp": args.temp, "gammas": args.gammas})
    trainer.seed_everything(seed)
    raw = ctx["DiGemo"](A, [1024, 342, 300], 7).to(0)
    n_params = sum(p.numel() for p in raw.parameters())
    model = ctx["DDP"](raw, device_ids=[0], output_device=0,
                       find_unused_parameters=True)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.l2, amsgrad=True)
    loss_fn, kl_fn = nn.NLLLoss(), nn.KLDivLoss(reduction="batchmean")

    grad_norms = []
    orig_step = optimizer.step

    def step_hook(*a, **kw):
        sq = 0.0
        for p in model.parameters():
            if p.grad is not None:
                sq += float(p.grad.detach().pow(2).sum())
        grad_norms.append(math.sqrt(sq))
        return orig_step(*a, **kw)

    optimizer.step = step_hook
    epochs, per_class_rows, snapshots = [], [], []

    for e in range(args.epochs):
        # The author calls a setup_samplers() that rebuilds the samplers and
        # loses them, so the DataLoader keeps the samplers made before the loop
        # and set_epoch() is never called on the ones actually used. The shuffle
        # order is therefore identical every epoch. That is reproduced here on
        # purpose, so this baseline stays comparable to the published numbers.
        grad_norms.clear()
        t0 = time.time()
        tr = trainer.train_or_eval_model(
            model, loss_fn, kl_fn, ctx["train_loader"], ctx["cuda"], "tva",
            optimizer, True, "distil", args.gammas, args.temp, None, seed)
        train_secs = time.time() - t0
        grads = list(grad_norms)

        trainer.train_or_eval_model(
            model, loss_fn, kl_fn, ctx["valid_loader"], ctx["cuda"], "tva",
            None, False, "distil", args.gammas, args.temp, None, seed)

        capture.clear()
        torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        te = trainer.train_or_eval_model(
            model, loss_fn, kl_fn, ctx["test_loader"], ctx["cuda"], "tva",
            None, False, "distil", args.gammas, args.temp, None, seed)
        test_secs = time.time() - t1
        test_loss, lab, pred_auth, test_acc, test_wf1 = te[0], te[1], te[2], te[3], te[4]

        probs = softmax(np.concatenate([c["fused"] for c in capture]))
        y = np.asarray(lab).reshape(-1).astype(int)
        if len(probs) != len(y):
            raise RuntimeError(f"seed {seed} epoch {e + 1}: {len(probs)} probs "
                               f"vs {len(y)} labels")
        pred = probs.argmax(axis=1)
        if float((pred == np.asarray(pred_auth).reshape(-1)).mean()) < 1.0:
            raise RuntimeError(f"seed {seed} epoch {e + 1}: argmax mismatch")
        mods = {name: softmax(np.concatenate([c[key] for c in capture]))
                for name, key in zip(MODALITIES, ("t", "v", "a"))}

        mb = L.metrics_block(y, pred, probs)
        if abs(mb["acc"] - test_acc) > 0.02 or abs(mb["wf1"] - test_wf1) > 0.02:
            raise RuntimeError(f"seed {seed} epoch {e + 1}: metric mismatch "
                               f"ours {mb['acc']}/{mb['wf1']} vs author "
                               f"{test_acc}/{test_wf1}")

        row = {
            "seed": seed, "epoch": e + 1, "lr": args.lr,
            "train_loss": tr[0], "train_acc": tr[3], "train_wf1": tr[4],
            "test_loss": test_loss, "test_acc": mb["acc"], "test_wf1": mb["wf1"],
            "test_macro_f1": mb["macro_f1"],
            "ece10": mb["ece10"], "brier": mb["brier"], "nll": mb["nll"],
            "mean_confidence": mb["mean_confidence"],
            "mean_entropy": mb["mean_entropy"],
            "epoch_secs": round(train_secs + test_secs, 2),
            "train_secs": round(train_secs, 2), "test_secs": round(test_secs, 2),
            "infer_ms_per_utt": round(test_secs * 1000.0 / max(1, len(y)), 4),
            "peak_vram_mb": torch.cuda.max_memory_allocated() / 1024 ** 2,
            "grad_norm_mean": float(np.mean(grads)) if grads else None,
            "grad_norm_max": float(np.max(grads)) if grads else None,
        }
        for name, arr in mods.items():
            row["acc_unimodal_" + name] = float((arr.argmax(1) == y).mean() * 100)
        epochs.append(row)
        for cls, d in mb["per_class"].items():
            per_class_rows.append({"seed": seed, "epoch": e + 1, "emotion": cls, **d})
        snapshots.append({"epoch": e + 1, "probs": probs, "y": y, "pred": pred,
                          "mods": mods})

        print(f"seed {seed} epoch {e + 1:3d}/{args.epochs} "
              f"train_loss={tr[0]:.4f} test_wf1={mb['wf1']:.2f} "
              f"macro={mb['macro_f1']:.2f} "
              f"ece={mb['ece10']:.4f} t={row['epoch_secs']:.1f}s", flush=True)

    return {"seed": seed, "n_params": n_params, "epochs": epochs,
            "per_class_rows": per_class_rows, "snapshots": snapshots}


def finalize_seed(args, seed, res, testset, outdir):
    best_i = int(np.argmax([r["test_wf1"] for r in res["epochs"]]))
    b = res["snapshots"][best_i]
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
        "experiment": "DiGemo", "dataset": "MELD", "seed": seed,
        "run_tag": os.path.basename(args.outdir.rstrip("/")),
        "started": L.iso(args.started), "finished": L.iso(L.utc_now()),
        "wall_secs": round(time.time() - args.t_start, 1),
        "env": L.runtime_env(), "args": {k: v for k, v in vars(args).items()
                                         if k not in ("started", "t_start")},
        "n_params": res["n_params"],
        "data": L.file_sig(args.data), "repo_head": L.git_head(args.repo),
        "runner": L.file_sig(os.path.abspath(__file__)),
        "best_epoch": b["epoch"],
        "instrumentation": "class-level hook on DiGemo.forward plus an "
                           "optimizer.step hook; author model.py, dataloader.py "
                           "and trainer.py unmodified",
        "recorded": "per-epoch loss/acc/wf1/macro-f1/ECE/Brier/NLL, "
                    "per-class report, grad-norm mean+max, peak VRAM, timings, "
                    "unimodal text/audio/visual accuracy, per-utterance 7-way "
                    "softmax, best-epoch rows aligned to dialogue/utterance/"
                    "speaker/text",
        "known_deviation": "the author's run.py cannot be imported (it parses "
                           "argv at module scope); its DDP + DistributedSampler "
                           "+ AdamW wiring is reproduced here",
    }
    npz = {"probs_by_epoch": np.stack([d["probs"] for d in res["snapshots"]]),
           "labels": b["y"], "preds": b["pred"],
           "epoch_ids": np.array([d["epoch"] for d in res["snapshots"]]),
           "best_epoch_index": np.array(best_i)}
    for name in MODALITIES:
        npz["probs_" + name] = np.stack([d["mods"][name] for d in res["snapshots"]])
    L.write_run(outdir, meta, res["epochs"], res["per_class_rows"], best, utt,
                L.confusion(b["y"], b["pred"]),
                L.gold_pred_pairs(b["y"], b["pred"]), spk, npz, "",
                L.pip_freeze(sys.executable))
    return {"seed": seed, "epoch": b["epoch"], "acc": best["acc"],
            "wf1": best["wf1"], "macro_f1": best["macro_f1"],
            "ece10": best["ece10"]}


def aggregate(results, outdir):
    import json
    import statistics

    keys = ["acc", "wf1", "macro_f1", "ece10"]
    agg = {"n_seeds": len(results), "per_seed": results}
    for k in keys:
        vals = [r[k] for r in results]
        agg[k] = {"mean": statistics.mean(vals),
                  "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                  "min": min(vals), "max": max(vals)}
    with open(os.path.join(outdir, "aggregate.json"), "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)
    lines = ["# DiGemo / MELD — multi-seed aggregate", "",
             f"seeds: {len(results)}", "",
             "| metric | mean | std | min | max |", "|---|---|---|---|---|"]
    for k in keys:
        d = agg[k]
        lines.append(f"| {k} | {d['mean']:.2f} | {d['std']:.2f} | "
                     f"{d['min']:.2f} | {d['max']:.2f} |")
    lines += ["", "| seed | best epoch | acc | wf1 | macro F1 | ECE |",
              "|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['seed']} | {r['epoch']} | {r['acc']:.2f} | "
                     f"{r['wf1']:.2f} | {r['macro_f1']:.2f} | {r['ece10']:.4f} |")
    with open(os.path.join(outdir, "aggregate.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return agg


def main():
    args = parse()
    args.started, args.t_start = L.utc_now(), time.time()
    args.seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    os.makedirs(args.outdir, exist_ok=True)
    os.chdir(args.repo)
    sys.path.insert(0, args.repo)
    print(f"repo={args.repo} epochs={args.epochs} seeds={args.seeds}")

    import trainer
    ctx = build(args)
    capture = install_hooks(ctx["DiGemo"])
    print(f"test dialogues={len(ctx['testset'].keys)}")

    results = []
    for seed in args.seeds:
        outdir = os.path.join(args.outdir, f"seed_{seed}")
        res = run_seed(seed, args, ctx, capture, trainer)
        r = finalize_seed(args, seed, res, ctx["testset"], outdir)
        results.append(r)
        print(f"seed {seed} done: wf1={r['wf1']:.2f} at epoch {r['epoch']}")
        del res
        ctx["torch"].cuda.empty_cache()

    aggregate(results, args.outdir)
    ctx["dist"].destroy_process_group()


if __name__ == "__main__":
    main()
