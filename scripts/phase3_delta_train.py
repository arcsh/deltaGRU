#!/usr/bin/env python3
"""Phase 3: delta-aware fine-tune, static prune control, signal-dependence."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_audio import build_stream, find_sc_root
from src.data_audio_cached import CachedSpeechDataset
from src.data_imu import ACTIVITY, IMUWindowDataset, load_all_streams
from src.delta_gru import DeltaGRU
from src.models import DeltaGRUClassifier, GRUClassifier
from src.utils import CKPT, CACHE, log_run, save_json, seed_all


def collate_pad(batch):
    xs, ys = zip(*batch)
    T = max(x.shape[0] for x in xs)
    I = xs[0].shape[1]
    out = torch.zeros(len(xs), T, I)
    for i, x in enumerate(xs):
        out[i, : x.shape[0]] = x
    return out, torch.tensor(ys, dtype=torch.long)


def accuracy(model, loader, device, delta=False):
    model.eval()
    correct = total = 0
    macs = dense = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if delta:
                logits, stats = model(x, count=True)
                macs += stats.macs
                dense += stats.dense_macs
            else:
                logits = model(x)
            correct += (logits.argmax(-1) == y).sum().item()
            total += y.numel()
    out = {"acc": correct / max(total, 1), "n": total}
    if delta and dense:
        out["mac_ratio"] = macs / dense
        out["gamma"] = 1 - out["mac_ratio"]
    return out


def finetune_delta(
    dense: GRUClassifier,
    train_loader,
    val_loader,
    test_loader,
    theta_x,
    theta_h,
    device,
    steps=400,
    lr=1e-4,
    l1_delta=1e-4,
    name="delta_ft",
):
    model = DeltaGRUClassifier(
        dense.gru.input_size,
        dense.hidden_size,
        dense.fc.out_features,
        theta_x=theta_x,
        theta_h=theta_h,
        ste=True,
    ).to(device)
    model.load_dense(dense)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    model.train()
    it = iter(train_loader)
    t0 = time.time()
    for step in range(steps):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(train_loader)
            x, y = next(it)
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        # STE path: need grads through delta
        out, h, stats = model.gru(x, count=False)
        logits = model.fc(out[:, -1])
        loss = crit(logits, y)
        # optional L1 on last-step deltas approx: encourage sparse hidden via activation L1
        if l1_delta > 0:
            loss = loss + l1_delta * out.abs().mean()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"  {name} step{step} loss={loss.item():.4f}")
    model.gru.cell.ste = False
    val = accuracy(model, val_loader, device, delta=True)
    test = accuracy(model, test_loader, device, delta=True)
    # posthoc at same θ for comparison
    post = DeltaGRUClassifier(
        dense.gru.input_size, dense.hidden_size, dense.fc.out_features, theta_x, theta_h
    ).to(device)
    post.load_dense(dense)
    posthoc = accuracy(post, test_loader, device, delta=True)
    ckpt = CKPT / f"{name}.pt"
    torch.save({"model": model.state_dict(), "theta_x": theta_x, "theta_h": theta_h, "test": test}, ckpt)
    rec = {
        "phase": 3,
        "kind": "delta_finetune",
        "name": name,
        "theta_x": theta_x,
        "theta_h": theta_h,
        "val": val,
        "test": test,
        "posthoc_test": posthoc,
        "steps": steps,
        "elapsed_s": time.time() - t0,
    }
    log_run(rec)
    print(f"{name}: delta-ft acc={test['acc']:.4f} Γ={test.get('gamma',0):.3f} | posthoc={posthoc['acc']:.4f}")
    return rec


def static_prune_control(
    dense: GRUClassifier,
    train_loader,
    test_loader,
    target_mac_ratio: float,
    device,
    steps=400,
    lr=1e-4,
    name="prune",
):
    """Magnitude-prune weights to match average ops ratio, then fine-tune."""
    model = GRUClassifier(dense.gru.input_size, dense.hidden_size, dense.fc.out_features).to(device)
    model.load_state_dict(dense.state_dict())
    # prune amount: keep fraction ~= target_mac_ratio of weights
    amount = max(0.0, min(0.95, 1.0 - target_mac_ratio))
    for module in [model.gru]:
        prune.l1_unstructured(model.gru, name="weight_ih_l0", amount=amount)
        prune.l1_unstructured(model.gru, name="weight_hh_l0", amount=amount)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    it = iter(train_loader)
    t0 = time.time()
    for step in range(steps):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(train_loader)
            x, y = next(it)
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = crit(model(x), y)
        loss.backward()
        opt.step()
    # permanent prune
    prune.remove(model.gru, "weight_ih_l0")
    prune.remove(model.gru, "weight_hh_l0")
    # count nonzero weight fraction as proxy for ops
    w_ih = model.gru.weight_ih_l0
    w_hh = model.gru.weight_hh_l0
    nz = (w_ih != 0).sum().item() + (w_hh != 0).sum().item()
    tot = w_ih.numel() + w_hh.numel()
    weight_keep = nz / tot
    test = accuracy(model, test_loader, device, delta=False)
    test["mac_ratio"] = weight_keep  # static sparsity → ops ratio proxy
    test["gamma"] = 1 - weight_keep
    ckpt = CKPT / f"{name}.pt"
    torch.save({"model": model.state_dict(), "amount": amount, "weight_keep": weight_keep, "test": test}, ckpt)
    rec = {
        "phase": 3,
        "kind": "static_prune",
        "name": name,
        "target_mac_ratio": target_mac_ratio,
        "amount": amount,
        "weight_keep": weight_keep,
        "test": test,
        "steps": steps,
        "elapsed_s": time.time() - t0,
    }
    log_run(rec)
    print(f"{name}: prune keep={weight_keep:.3f} acc={test['acc']:.4f}")
    return rec, model


def signal_dependence_imu(dense, theta_x, theta_h, device, hidden=64):
    """Γ by activity on long test streams."""
    blob = torch.load(CACHE / "imu_streams.pt", weights_only=False)
    model = DeltaGRUClassifier(6, hidden, 6, theta_x, theta_h).to(device)
    model.load_dense(dense)
    model.eval()
    by_act = {k: {"macs": 0, "dense": 0, "steps": 0} for k in range(1, 7)}
    with torch.no_grad():
        for st in blob["test"]:
            x = torch.from_numpy(st["x"]).unsqueeze(0).to(device)
            y = st["y"]
            # run step-by-step to attribute ops to activity
            cell = model.gru.cell
            state = cell.init_state(1, device, x.dtype)
            for t in range(x.shape[1]):
                from src.delta_gru import DeltaStats

                stats = DeltaStats()
                _, state = cell.forward_step(x[:, t], state, count=True, stats=stats)
                act = int(y[t])
                if act < 1 or act > 6:
                    continue
                by_act[act]["macs"] += stats.macs
                by_act[act]["dense"] += stats.dense_macs
                by_act[act]["steps"] += 1
    out = {}
    for a, v in by_act.items():
        ratio = v["macs"] / max(v["dense"], 1)
        out[ACTIVITY[a]] = {
            "gamma": 1 - ratio,
            "mac_ratio": ratio,
            "steps": v["steps"],
        }
    return out


def signal_dependence_audio(dense, theta_x, theta_h, device, hidden=64):
    root = find_sc_root()
    stream = build_stream(root, duration_s=45.0, seed=7, split="testing")
    model = DeltaGRUClassifier(40, hidden, 12, theta_x, theta_h).to(device)
    model.load_dense(dense)
    model.eval()
    tags = {0: "silence", 1: "noise", 2: "speech"}
    by = {k: {"macs": 0, "dense": 0, "steps": 0} for k in tags}
    x = torch.from_numpy(stream["x"]).unsqueeze(0).to(device)
    tag = stream["tag"]
    from src.delta_gru import DeltaStats

    with torch.no_grad():
        cell = model.gru.cell
        state = cell.init_state(1, device, x.dtype)
        for t in range(x.shape[1]):
            stats = DeltaStats()
            _, state = cell.forward_step(x[:, t], state, count=True, stats=stats)
            tg = int(tag[t])
            by[tg]["macs"] += stats.macs
            by[tg]["dense"] += stats.dense_macs
            by[tg]["steps"] += 1
    out = {}
    for k, name in tags.items():
        v = by[k]
        ratio = v["macs"] / max(v["dense"], 1)
        out[name] = {"gamma": 1 - ratio, "mac_ratio": ratio, "steps": v["steps"]}
    # also save stream for figures
    torch.save(stream, CACHE / "audio_stream_demo.pt")
    return out, stream


def load_operating_points():
    """Prefer phase2-written picks (full-test ≤1%); recompute only if missing."""
    op_path = ROOT / "results" / "phase3_operating_points.json"
    if op_path.exists():
        return json.loads(op_path.read_text())
    rows = json.loads((ROOT / "results" / "phase2_posthoc.json").read_text())
    # inline minimal picker (same rule as phase2)
    picks = {}
    for task in ("imu", "audio"):
        sub = [r for r in rows if r["task"] == task]
        dense0 = next(r for r in sub if r["theta_x"] == 0 and r["theta_h"] == 0)
        base = dense0["acc"]
        good = [r for r in sub if r["acc"] >= base - 0.01] or [
            r for r in sub if r["acc"] >= base - 0.02
        ]
        best = max(good, key=lambda r: r["gamma"])
        mid = sorted(sub, key=lambda r: abs(r["gamma"] - 0.5))[0]
        picks[task] = {"best_1pct": best, "mid": mid, "dense_theta0": dense0}
    save_json(op_path, picks)
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    seed_all(42)
    device = torch.device(args.device)
    H = args.hidden

    picks = load_operating_points()
    save_json(ROOT / "results" / "phase3_operating_points.json", picks)

    # loaders
    blob = torch.load(CACHE / "imu_streams.pt", weights_only=False)
    imu_tr = DataLoader(IMUWindowDataset(blob["train"], 128, 64), 32, True, collate_fn=collate_pad)
    imu_va = DataLoader(IMUWindowDataset(blob["val"], 128, 64), 32, False, collate_fn=collate_pad)
    imu_te = DataLoader(IMUWindowDataset(blob["test"], 128, 64), 32, False, collate_fn=collate_pad)
    au_tr = DataLoader(CachedSpeechDataset("train"), 32, True, collate_fn=collate_pad)
    au_va = DataLoader(CachedSpeechDataset("validation"), 32, False, collate_fn=collate_pad)
    au_te = DataLoader(CachedSpeechDataset("testing"), 32, False, collate_fn=collate_pad)

    results = {"delta_ft": [], "prune": [], "signal": {}}

    for task, inp, ncls, tr, va, te, dense_name in [
        ("imu", 6, 6, imu_tr, imu_va, imu_te, f"imu_dense_h{H}"),
        ("audio", 40, 12, au_tr, au_va, au_te, f"audio_dense_h{H}"),
    ]:
        ckpt = torch.load(CKPT / f"{dense_name}.pt", weights_only=False)
        dense = GRUClassifier(inp, H, ncls).to(device)
        dense.load_state_dict(ckpt["model"])
        # 3-4 θ targets from picks + extras
        targets = []
        b = picks[task]["best_1pct"]
        m = picks[task]["mid"]
        targets.append((b["theta_x"], b["theta_h"], "best1pct"))
        targets.append((m["theta_x"], m["theta_h"], "mid"))
        targets.append((0.1, 0.1, "th01"))
        targets.append((0.3, 0.3, "th03"))
        for tx, th, tag in targets:
            rec = finetune_delta(
                dense, tr, va, te, tx, th, device, steps=args.steps, name=f"{task}_delta_{tag}_h{H}"
            )
            results["delta_ft"].append(rec)
            # matched prune control at same mac_ratio as posthoc/delta
            mac_r = rec["posthoc_test"].get("mac_ratio", 0.5)
            prec, _ = static_prune_control(
                dense, tr, te, mac_r, device, steps=args.steps, name=f"{task}_prune_{tag}_h{H}"
            )
            results["prune"].append(prec)

        if task == "imu":
            tx, th = b["theta_x"], b["theta_h"]
            results["signal"]["imu"] = signal_dependence_imu(dense, tx, th, device, H)
            print("IMU signal Γ:", json.dumps(results["signal"]["imu"], indent=2))
        else:
            tx, th = b["theta_x"], b["theta_h"]
            sig, _ = signal_dependence_audio(dense, tx, th, device, H)
            results["signal"]["audio"] = sig
            print("Audio signal Γ:", json.dumps(sig, indent=2))

    save_json(ROOT / "results" / "phase3_summary.json", results)
    print("PHASE3 DONE")


if __name__ == "__main__":
    main()
