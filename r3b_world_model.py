#!/usr/bin/env python3
"""R3b: does a small world model beat "nothing changes"?  (state-space, numpy, CPU)

Pre-declared protocol -- fixed before the first run, not tuned afterwards:
  data      transitions parquet from transition_writer.py. Model inputs are read from
            the file's stored list (qrius.model_inputs), never by exclusion.
  features  the stored inputs, with act_buttons expanded to its bits and ego_yaw as
            sin/cos, plus own-team motion history: ego and teammate position change
            over the previous step of the same round (past, legitimately known).
  target    the change of every obs feature over one step (next_c - c; yaw wrapped),
            except ego_is_ct (constant within a round) and any feature that never
            changes in train.
  split     fewer than 5 units: by whole rounds -- test = 5, 10, 15, 20, val = 3, 13,
            train = the rest. Otherwise by whole MATCHES (all maps of one match, from
            the batch manifest's source archive; falls back to the map id): ~20% test,
            ~10% val, chosen by a hash of the id (independent of file order) -- so the
            test is generalisation to unseen matches. Normalisation: train only.
  sampling  --max-rows-per-demo keeps memory bounded: history is computed on each full
            map first, then rows are sampled (fixed seed per map).
  headline  test MSE in units of each target's train std, over all targets except
            ego_pitch / ego_yaw (given exactly by the action), as a ratio to
            persistence (predict no change). Below 1.0 = beats persistence.
            Also reported per test round: one demo is only 20 rounds, so treat the
            first number as "the method runs", not the final figure.
  models    persistence; MLP on obs + history only; MLP on obs + history + action.
  added after the first run (a stricter bar, never an easier one): a constant-
            velocity baseline that repeats each position's change over the previous
            step. The first run showed most of the gain over persistence is momentum,
            so persistence alone flatters any model that sees motion history.

Usage:  python3 r3b_world_model.py data/inferno.transitions.parquet
Python 3.9 compatible; numpy + pandas + pyarrow only.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import zlib
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TEST_ROUNDS = (5, 10, 15, 20)
VAL_ROUNDS = (3, 13)
POS = ("X", "Y", "Z")
N_MATES = 4
AIM = ("ego_pitch", "ego_yaw")


# ---------------------------------------------------------------- data
def load(path):
    md = pq.read_schema(path).metadata or {}
    if b"qrius.model_inputs" not in md:
        sys.exit("no stored model-input list in %s -- regenerate with transition_writer.py" % path)
    inputs = json.loads(md[b"qrius.model_inputs"])
    groups = json.loads(md[b"qrius.column_groups"])
    bad = [c for c in inputs if c.startswith(("next_", "tgt_")) or c in groups["meta"]]
    if bad:
        sys.exit("refusing: stored inputs contain non-input columns %s" % bad)
    df = pd.read_parquet(path)
    if "round_idx" not in df.columns:
        sys.exit("no round labels -- regenerate transitions with round events")
    return df, inputs, groups


def read_manifest(folder):
    """demo id -> match key (source archive, browser '(1)' re-downloads folded together)."""
    path = os.path.join(folder, "manifest.csv")
    out = {}
    if os.path.exists(path):
        with open(path) as f:
            for r in csv.DictReader(f):
                if r.get("status") == "ok":
                    out[r["id"]] = re.sub(r" \(\d+\)(?=\.[^.]+$)", "", r["source"])
    return out


def load_many(paths, max_rows=0, seed=0):
    frames, inputs, groups, steps, manifests = [], None, None, [], {}
    hist_cols = ["hist_ok"] + ["hist_d_" + c for c in history_cols()]
    for p in paths:
        df, inp, grp = load(p)
        if inputs is None:
            inputs, groups = inp, grp
        elif inp != inputs:
            sys.exit("model-input lists differ between files (%s) -- regenerate all" % p)
        if "demo" not in df.columns:
            df["demo"] = os.path.basename(p).split(".")[0]
        folder = os.path.dirname(os.path.abspath(p))
        if folder not in manifests:
            manifests[folder] = read_manifest(folder)
        did = str(df["demo"].iloc[0])
        df["match"] = manifests[folder].get(did, did)
        need = set(inputs) | set(groups["obs"]) | set("next_" + c for c in groups["obs"]) | \
            {"demo", "match", "tick", "next_tick", "ego", "round_idx"}
        df = df[[c for c in df.columns if c in need]]
        step = int(round(float((df["next_tick"] - df["tick"]).median())))
        steps.append(step)
        df, hist = add_history(df, step)
        df = pd.concat([df, hist], axis=1)
        if max_rows and len(df) > max_rows:
            rng = np.random.default_rng(seed + zlib.crc32(did.encode()))
            df = df.iloc[np.sort(rng.choice(len(df), max_rows, replace=False))]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    return df, inputs, groups, hist_cols, int(np.median(steps))


def split_units(df):
    """Few units: hold out whole rounds. Five or more: hold out whole matches (or maps)."""
    key = "match" if "match" in df.columns else ("demo" if "demo" in df.columns else None)
    units = sorted(df[key].unique()) if key else []
    if len(units) < 5:
        return split_rounds(df["round_idx"].to_numpy()), "round", df["round_idx"].to_numpy()
    order = sorted(units, key=lambda d: hashlib.md5(str(d).encode()).hexdigest())
    n_test = max(1, int(round(0.2 * len(order))))
    n_val = max(1, int(round(0.1 * len(order))))
    d = df[key].to_numpy()
    test = np.isin(d, order[:n_test])
    val = np.isin(d, order[n_test:n_test + n_val])
    return {"train": ~(test | val), "val": val, "test": test}, key, d


def history_cols():
    return ["ego_" + p for p in POS] + ["mate%d_%s" % (i, p) for i in range(N_MATES) for p in POS]


def add_history(df, step):
    """Position change over the previous step of the SAME ego and round (0 + flag if none)."""
    keys = [k for k in ("demo", "ego", "round_idx") if k in df.columns]   # never link matches
    df = df.sort_values(keys + ["tick"]).reset_index(drop=True)
    g = df.groupby(keys, sort=False)
    ok = ((df["tick"] - g["tick"].shift(1)) == step).to_numpy()
    hist = {"hist_ok": ok.astype(np.float32)}
    for c in history_cols():
        d = (df[c] - g[c].shift(1)).to_numpy(dtype=np.float64)
        hist["hist_d_" + c] = np.where(ok, d, 0.0).astype(np.float32)
    return df, pd.DataFrame(hist)


def split_rounds(round_idx):
    r = np.asarray(round_idx)
    test = np.isin(r, TEST_ROUNDS)
    val = np.isin(r, VAL_ROUNDS)
    return {"train": ~(test | val), "val": val, "test": test}


def button_bits(buttons):
    b = np.bitwise_or.reduce(np.asarray(buttons, dtype=np.uint64))
    return [k for k in range(64) if (int(b) >> k) & 1]


def features(df, hist, inputs, bits, with_action):
    cols, names = [], []
    for c in inputs:
        if c.startswith("act_") and not with_action:
            continue
        if c == "act_buttons":
            b = df[c].to_numpy().astype(np.uint64)
            for k in bits:
                cols.append(((b >> np.uint64(k)) & np.uint64(1)).astype(np.float32))
                names.append("btn%d" % k)
        elif c == "ego_yaw":
            r = np.deg2rad(df[c].to_numpy(dtype=np.float64))
            cols += [np.sin(r).astype(np.float32), np.cos(r).astype(np.float32)]
            names += ["ego_yaw_sin", "ego_yaw_cos"]
        else:
            cols.append(df[c].to_numpy(dtype=np.float32))
            names.append(c)
    for c in hist.columns:
        cols.append(hist[c].to_numpy(dtype=np.float32))
        names.append(c)
    return np.stack(cols, 1), names


def targets(df, tcols):
    out = []
    for c in tcols:
        d = df["next_" + c].to_numpy(dtype=np.float64) - df[c].to_numpy(dtype=np.float64)
        if c == "ego_yaw":
            d = ((d + 180.0) % 360.0) - 180.0
        out.append(d.astype(np.float32))
    return np.stack(out, 1)


def group_of(c):
    if c in ("ego_X", "ego_Y", "ego_Z"):
        return "ego position"
    if c in AIM:
        return "ego aim (= action; not in headline)"
    if c.startswith("ego_"):
        return "ego status"
    if c.startswith("mate"):
        return "teammates"
    return "enemies (masked obs)"


# ---------------------------------------------------------------- model
class MLP(object):
    """ReLU MLP with hand-written backprop for mean-squared error."""

    def __init__(self, sizes, seed):
        rng = np.random.default_rng(seed)
        self.W = [(rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32)
                  for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b, np.float32) for b in sizes[1:]]
        self.W[-1] *= 0.1

    def forward(self, x):
        acts, h = [x], x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0)
            acts.append(h)
        return h, acts

    def grads(self, x, y):
        out, acts = self.forward(x)
        g = 2.0 * (out - y) / (x.shape[0] * y.shape[1])
        loss = float(np.mean((out - y) ** 2))
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ g
            gb[i] = g.sum(0)
            if i > 0:
                g = (g @ self.W[i].T) * (acts[i] > 0)
        return loss, gW, gb


class Adam(object):
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


def masked_mse(pred, y, cols):
    return float(np.mean((pred[:, cols] - y[:, cols]) ** 2))


def train(Xtr, Ytr, Xva, Yva, head, args):
    model = MLP([Xtr.shape[1], args.hidden, args.hidden, Ytr.shape[1]], args.seed)
    opt = Adam(model.W + model.b, args.lr)
    rng = np.random.default_rng(args.seed)
    best, best_state, bad, ep = np.inf, None, 0, 0
    for ep in range(1, args.epochs + 1):
        idx = rng.permutation(len(Xtr))
        for s in range(0, len(idx), args.batch):
            j = idx[s:s + args.batch]
            _, gW, gb = model.grads(Xtr[j], Ytr[j])
            opt.step(gW + gb)
        va = masked_mse(model.forward(Xva)[0], Yva, head)
        if va < best - 1e-5:
            best, bad = va, 0
            best_state = ([w.copy() for w in model.W], [b.copy() for b in model.b])
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.W, model.b = best_state
    return model, ep, best


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="R3b world model vs baselines (see module docstring)")
    ap.add_argument("transitions", nargs="+", help="one or more transitions parquet files")
    ap.add_argument("--out", help="results json (default next to the first input)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rows-per-demo", type=int, default=0,
                    help="sample this many rows per map after history (0 = all)")
    ap.add_argument("--only", choices=("both", "action", "noaction"), default="both",
                    help="train one model per run; results merge into the same json")
    args = ap.parse_args()
    t_start = time.time()

    df, inputs, groups, hist_cols, step = load_many(args.transitions, args.max_rows_per_demo, args.seed)
    hist = df[hist_cols]
    sp, unit, unit_ids = split_units(df)
    tr, va, te = sp["train"], sp["val"], sp["test"]

    tcols = [c for c in groups["obs"] if c != "ego_is_ct"]
    Yraw = targets(df, tcols)
    sd = Yraw[tr].std(0)
    keep = sd > 1e-8
    dropped = [c for c, k in zip(tcols, keep) if not k]
    tcols = [c for c, k in zip(tcols, keep) if k]
    Y = (Yraw[:, keep] / sd[keep]).astype(np.float32)
    del Yraw
    head = np.array([c not in AIM for c in tcols])
    grp = sorted(set(group_of(c) for c in tcols))
    gidx = {g: np.array([group_of(c) == g for c in tcols]) for g in grp}
    bits = button_bits(df.loc[tr, "act_buttons"])

    zero = np.zeros_like(Y[te])
    persist = masked_mse(zero, Y[te], head)
    sdk = sd[keep]
    vel = np.zeros_like(Y[te])
    hist_te = hist[te]
    for j, c in enumerate(tcols):
        if "hist_d_" + c in hist.columns:
            vel[:, j] = hist_te["hist_d_" + c].to_numpy(dtype=np.float32) / sdk[j]
    cv = masked_mse(vel, Y[te], head)
    gr = lambda pred, g: masked_mse(pred, Y[te], gidx[g]) / max(masked_mse(zero, Y[te], gidx[g]), 1e-12)
    u_te = unit_ids[te]
    units = sorted(set(u_te.tolist()))
    res = {"protocol": {"split_unit": unit, "units": int(len(set(unit_ids.tolist()))),
                        "maps": int(df["demo"].nunique()), "test_units": [str(u) for u in units],
                        "val_units": sorted(set(str(u) for u in unit_ids[va])), "step_ticks": step,
                        "max_rows_per_demo": args.max_rows_per_demo,
                        "rows": {k: int(v.sum()) for k, v in sp.items()},
                        "targets": len(tcols), "dropped_constant_targets": dropped,
                        "button_bits_used": bits},
           "persistence_test_mse": persist, "constant_velocity_test_mse": cv,
           "constant_velocity_ratio_vs_persistence": cv / persist,
           "constant_velocity_per_group_ratio": {g: gr(vel, g) for g in grp}, "models": {}}
    print("rows  train %d | val %d | test %d  | split by %s: %d units, %d test (%d maps)"
          % (tr.sum(), va.sum(), te.sum(), unit, res["protocol"]["units"], len(units), df["demo"].nunique()))
    print("%-26s -> test ratio vs persistence = %.3f" % ("constant velocity", cv / persist))

    runs = [("obs+history (no action)", False), ("obs+history+action", True)]
    runs = runs if args.only == "both" else [r for r in runs if r[1] == (args.only == "action")]
    for name, with_action in runs:
        X, names = features(df, hist, inputs, bits, with_action)
        mu, sx = X[tr].mean(0), X[tr].std(0)
        sx[sx < 1e-6] = 1.0
        X = ((X - mu) / sx).astype(np.float32)
        t0 = time.time()
        model, epochs, val_best = train(X[tr], Y[tr], X[va], Y[va], head, args)
        pred = model.forward(X[te])[0]
        del X
        m_te = masked_mse(pred, Y[te], head)
        per_unit, per_unit_cv = {}, {}
        for u in units:
            m = u_te == u
            per_unit[str(u)] = masked_mse(pred[m], Y[te][m], head) / masked_mse(zero[m], Y[te][m], head)
            per_unit_cv[str(u)] = masked_mse(pred[m], Y[te][m], head) / masked_mse(vel[m], Y[te][m], head)
        res["models"][name] = {"features": len(names), "epochs": epochs, "val_mse": val_best,
                               "test_mse": m_te, "ratio_vs_persistence": m_te / persist,
                               "ratio_vs_constant_velocity": m_te / cv,
                               "per_group_ratio": {g: gr(pred, g) for g in grp},
                               "per_test_unit_ratio": per_unit,
                               "per_test_unit_ratio_vs_constant_velocity": per_unit_cv,
                               "train_seconds": round(time.time() - t0, 1)}
        print("%-26s %3d feats %2d epochs %5.1fs -> vs persistence %.3f | vs const-vel %.3f"
              % (name, len(names), epochs, time.time() - t0, m_te / persist, m_te / cv))
        print("   per test %s vs const-vel: %s" % (unit, {k[:28]: round(v, 3) for k, v in per_unit_cv.items()}))

    out = args.out or (args.transitions[0].replace(".parquet", "") + ".r3b.json" if len(args.transitions) == 1
                       else os.path.join(os.path.dirname(args.transitions[0]), "r3b_multi.json"))
    if os.path.exists(out):
        try:
            old = json.load(open(out))
            if old.get("protocol") == res["protocol"]:
                old["models"].update(res["models"])
                res["models"] = old["models"]
        except ValueError:
            pass
    table = [("const-vel", res["constant_velocity_per_group_ratio"])] + \
            [(n.split(" ")[0][:12] + ("+act" if "action" in n and "no" not in n else ""), d["per_group_ratio"])
             for n, d in res["models"].items()]
    print("\nper-group ratio vs persistence (< 1 is better):")
    print("  %-38s" % "" + "".join("  %-14s" % h for h, _ in table))
    for g in grp:
        print("  %-38s" % g + "".join("  %-14.3f" % d[g] for _, d in table))
    if dropped:
        print("constant targets dropped:", dropped)
    with open(out, "w") as f:
        json.dump(res, f, indent=2, default=float)
    print("wrote %s   (total %.0fs)" % (out, time.time() - t_start))


if __name__ == "__main__":
    main()
