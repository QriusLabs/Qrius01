#!/usr/bin/env python3
"""R3b multi-step: does the world model stay accurate over open-loop rollouts?

Pre-declared protocol (fixed before the first run):
  train    the same action-conditioned MLP as r3b_world_model.py, same match split, same
           per-map sampling and seed.
  chains   drawn from the FULL maps of the held-out test matches: start points where one
           ego has 16 consecutive decision steps (no gaps) inside one round; up to
           --chains-per-map starts per map, sampled with the seed.
  rollout  open loop. Step 0 uses the true obs and true motion history; every later step
           feeds the model's OWN predicted obs, with history derived from its own
           predictions, plus the TRUE logged action for that step. Nothing else from
           the chain's future enters.
  score    (v2) at horizons 1, 2, 4, 8, 16 steps (8 ticks each): per target group, MSE
           scaled by each target's train one-step std, as a ratio to persistence (obs
           frozen at step 0) and to constant velocity (positions keep step 0's motion);
           headline = macro mean over groups (aim excluded). Enemy position is scored
           only where that enemy is visible at step 0 and at the horizon; during the
           rollout a hidden enemy's predicted position is reset to 0, mirroring the mask. Chains require 16 more steps
           of the same ego alive, so they lean towards longer-lived players; horizon 1
           is a sanity check against the one-step result, not a replacement for it.

Usage: python3 r3b_rollout.py data/demos_v2/*.transitions.parquet --max-rows-per-demo 10000
Python 3.9 compatible; numpy + pandas + pyarrow only.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from r3b_world_model import (AIM, add_history, button_bits, features, group_of, history_cols,
                             load, load_many, make_val_fn, prepare_targets, split_units,
                             target_groups, train)

HORIZONS = (1, 2, 4, 8, 16)


def chain_starts(df, step, H, limit, rng):
    """df sorted by (demo,) ego, round_idx, tick. Starts i with rows i..i+H consecutive for one
    ego in one round. Kept ticks lie on a grid with gaps >= step, so a span of exactly H*step
    over H+1 rows means every step is contiguous."""
    t, e, r = df["tick"].to_numpy(), df["ego"].to_numpy(), df["round_idx"].to_numpy()
    n = len(df)
    if n <= H:
        return np.array([], dtype=int)
    i = np.arange(n - H)
    ok = (t[i + H] - t[i] == H * step) & (e[i + H] == e[i]) & (r[i + H] == r[i])
    cand = np.flatnonzero(ok)
    if limit and len(cand) > limit:
        cand = np.sort(rng.choice(cand, limit, replace=False))
    return cand


def main():
    ap = argparse.ArgumentParser(description="R3b open-loop multi-step rollouts (see docstring)")
    ap.add_argument("transitions", nargs="+")
    ap.add_argument("--max-rows-per-demo", type=int, default=10000)
    ap.add_argument("--chains-per-map", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args()
    t_start = time.time()

    # ---- train exactly as r3b_world_model.py (action model) ----
    df, inputs, groups, hist_cols, step = load_many(args.transitions, args.max_rows_per_demo, args.seed)
    sp, unit, unit_ids = split_units(df)
    tr, va = sp["train"], sp["val"]
    test_units = sorted(set(unit_ids[sp["test"]].tolist()))
    obs_cols = list(groups["obs"])
    tcols, sdk, Y, W, _ = prepare_targets(df, groups, tr)
    grp, gidx, hg = target_groups(tcols)
    val_fn = make_val_fn(Y, W, va, gidx, hg)
    bits = button_bits(df.loc[tr, "act_buttons"])
    X, _ = features(df, df[hist_cols], inputs, bits, True)
    mu, sx = X[tr].mean(0), X[tr].std(0)
    sx[sx < 1e-6] = 1.0
    X = ((X - mu) / sx).astype(np.float32)
    model, epochs, _ = train(X[tr], Y[tr], W[tr], X[va], val_fn, args)
    test_demos = sorted(df.loc[np.isin(unit_ids, test_units), "demo"].unique())
    folder = os.path.dirname(os.path.abspath(args.transitions[0]))
    del X, Y, W, df
    t_train = time.time() - t_start

    # ---- chains from the full held-out maps ----
    H = max(HORIZONS)
    act_cols = [c for c in inputs if c.startswith("act_")]
    rng = np.random.default_rng(args.seed)
    OBS, BTN, DY, DP, HIST0 = [], [], [], [], []
    for d in test_demos:
        full, _, _ = load(os.path.join(folder, d + ".transitions.parquet"))
        full = full[[c for c in full.columns
                     if c in set(obs_cols) | set(act_cols) | {"demo", "tick", "ego", "round_idx"}]]
        full, h = add_history(full, step)
        s0 = chain_starts(full, step, H, args.chains_per_map, rng)
        if not len(s0):
            continue
        idx = s0[:, None] + np.arange(H + 1)[None, :]
        OBS.append(full[obs_cols].to_numpy(dtype=np.float64)[idx])
        BTN.append(full["act_buttons"].to_numpy().astype(np.uint64)[idx])
        DY.append(full["act_dyaw"].to_numpy(dtype=np.float64)[idx])
        DP.append(full["act_dpitch"].to_numpy(dtype=np.float64)[idx])
        HIST0.append(h[hist_cols].to_numpy(dtype=np.float64)[s0])
    OBS, BTN, DY, DP, HIST0 = (np.concatenate(a) for a in (OBS, BTN, DY, DP, HIST0))
    n = len(OBS)

    # ---- open-loop rollout: own predictions in, true logged actions in ----
    oi = {c: k for k, c in enumerate(obs_cols)}
    hc = history_cols()
    state, hist_now, preds = OBS[:, 0, :].copy(), HIST0.copy(), {}
    for s in range(H):
        sdf = pd.DataFrame(state, columns=obs_cols)
        sdf["act_buttons"], sdf["act_dyaw"], sdf["act_dpitch"] = BTN[:, s], DY[:, s], DP[:, s]
        Xs, _ = features(sdf, pd.DataFrame(hist_now, columns=hist_cols), inputs, bits, True)
        d = model.forward(((Xs - mu) / sx).astype(np.float32))[0].astype(np.float64) * sdk
        new = state.copy()
        for j, c in enumerate(tcols):
            new[:, oi[c]] += d[:, j]
        for j in range(5):                       # mirror the mask: hidden -> position 0
            hid = new[:, oi["enemy%d_vis" % j]] < 0.5
            for a in ("X", "Y", "Z"):
                new[hid, oi["enemy%d_%s" % (j, a)]] = 0.0
        y = new[:, oi["ego_yaw"]]
        new[:, oi["ego_yaw"]] = ((y + 180.0) % 360.0) - 180.0
        hn = np.zeros_like(hist_now)
        hn[:, 0] = 1.0
        for k, c in enumerate(hc, start=1):
            hn[:, k] = new[:, oi[c]] - state[:, oi[c]]
        state, hist_now = new, hn
        if s + 1 in HORIZONS:
            preds[s + 1] = state.copy()

    # ---- score vs persistence and constant velocity (v2: per group, macro) ----
    sdmap = {c: v for c, v in zip(tcols, sdk)}
    hcols = [c for c in tcols if c not in AIM]
    gnames = sorted(set(group_of(c) for c in hcols))

    def weights(h, cols):
        w = np.ones((n, len(cols)))
        for k, c in enumerate(cols):
            if c.startswith("enemy") and c[-1] in "XYZ" and "_" in c:
                j = c.split("_")[0][len("enemy"):]
                if j.isdigit():
                    w[:, k] = (OBS[:, 0, oi["enemy%s_vis" % j]] > 0.5) & (OBS[:, h, oi["enemy%s_vis" % j]] > 0.5)
        return w

    def mse(pred, true, cols, h):
        j = [oi[c] for c in cols]
        z = np.array([sdmap[c] for c in cols])
        w = weights(h, cols)
        return float(np.sum(w * ((pred[:, j] - true[:, j]) / z) ** 2) / w.sum()) if w.sum() > 0 else float("nan")

    res = {"protocol": {"version": 2, "split_unit": unit, "test_units": [str(u) for u in test_units],
                        "test_maps": len(test_demos), "chains": int(n), "horizons": HORIZONS,
                        "step_ticks": step, "seed": args.seed,
                        "max_rows_per_demo": args.max_rows_per_demo, "train_epochs": epochs},
           "horizons": {}}
    print("chains %d from %d held-out maps (%d matches) | trained %d epochs in %.0fs"
          % (n, len(test_demos), len(test_units), epochs, t_train))
    print("%-9s %10s %10s | %9s %9s %11s %11s %9s" % ("horizon", "macro/pers", "macro/cv", "ownpos/cv",
          "mates/cv", "enemypos/p", "enemyvis/p", "status/p"))
    for h in HORIZONS:
        true, p0 = OBS[:, h, :], OBS[:, 0, :]
        cvp = p0.copy()
        for k, c in enumerate(hc, start=1):
            cvp[:, oi[c]] += h * HIST0[:, k]
        g = {}
        for gname in gnames:
            cols = [c for c in hcols if group_of(c) == gname]
            m, pe, cv = mse(preds[h], true, cols, h), mse(p0, true, cols, h), mse(cvp, true, cols, h)
            g[gname] = {"vs_persistence": m / pe, "vs_const_vel": m / cv}
        mp = float(np.nanmean([g[x]["vs_persistence"] for x in gnames]))
        mc = float(np.nanmean([g[x]["vs_const_vel"] for x in gnames]))
        res["horizons"][str(h)] = {"macro_vs_persistence": mp, "macro_vs_const_vel": mc, "groups": g}
        print("%-9s %10.3f %10.3f | %9.3f %9.3f %11.3f %11.3f %9.3f" % (
            "%d(%.2fs)" % (h, h * step / 64.0), mp, mc, g["ego position"]["vs_const_vel"],
            g["teammates"]["vs_const_vel"], g["enemy position (while visible)"]["vs_persistence"],
            g["enemy visibility / count"]["vs_persistence"], g["ego status"]["vs_persistence"]))
    out = args.out or os.path.join(folder, "r3b_rollout.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2, default=float)
    print("wrote %s (total %.0fs)" % (out, time.time() - t_start))


if __name__ == "__main__":
    main()
