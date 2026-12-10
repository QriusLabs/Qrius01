#!/usr/bin/env python3
"""Turn a per-tick parquet from parse_demo.py into masked planning transitions (R3a).

Each output row = one (ego player, decision step):
    obs_t  ->  action chunk  ->  obs_{t+K}
plus the full (unmasked) enemy state at t+K as TRAINING TARGETS ONLY (tgt_* columns).

Masking is radar-level: an enemy's position enters the ego's observation only if
its approximate_spotted_by list shares a steamid with the ego's team at that tick.
Hidden enemies are zeroed with vis=0. Enemy health is never observed (the HUD does
not show it); the count of enemies alive is (the HUD does). tgt_* columns must
never be fed to the encoder.

Action = buttons OR'd over the K ticks of the chunk (uint64)
       + aim delta between t and t+K (dyaw wrapped to [-180, 180), dpitch).

Transitions are confined to live round windows (freeze-time end -> round end),
read from the .events.parquet sidecar that parse_demo.py writes. Each row carries
round_idx, round_won (did the ego's side win), ticks_to_end and terminal (last
step of the round) -- the critic's targets. Without the sidecar the writer stops,
unless --no-rounds is passed.

    python3 parse_demo.py data/match.dem data/match.ticks.parquet --rate 1
    python3 transition_writer.py data/match.ticks.parquet data/match.transitions.parquet --chunk 8

Python 3.9 compatible; pandas/numpy; parquet via pyarrow (features available in 21+).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

N_MATES, N_ENEMIES = 4, 5
EGO_FEATS = ["X", "Y", "Z", "pitch", "yaw", "health"]
MATE_FEATS = ["X", "Y", "Z", "health"]      # teammates' HP is on the HUD
ENEMY_FEATS = ["X", "Y", "Z"]               # enemy HP is not
REQUIRED = ["tick", "steamid", "team_num", "is_alive", "buttons",
            "approximate_spotted_by", "X", "Y", "Z", "pitch", "yaw", "health"]


def wrap_deg(d):
    return ((d + 180.0) % 360.0) - 180.0


def ids_of(spotted_by):
    """approximate_spotted_by cell -> set of int steamids (list / ndarray / None)."""
    if spotted_by is None:
        return set()
    try:
        return {int(s) for s in spotted_by}
    except TypeError:
        return set()


def enemy_visible(spotted_by, team_ids):
    """Radar rule: visible iff at least one spotter is on the ego's team."""
    return bool(ids_of(spotted_by) & team_ids)


def snapshot(rows, ego_id):
    """Masked obs + full enemy targets for one ego at one tick.
    rows: list of dicts for that tick (one per player). Returns (obs, tgt) or None."""
    ego = next((r for r in rows if int(r["steamid"]) == ego_id), None)
    if ego is None:
        return None
    team = int(ego["team_num"])
    team_ids = {int(r["steamid"]) for r in rows if int(r["team_num"]) == team}
    mates = sorted((r for r in rows if int(r["team_num"]) == team and int(r["steamid"]) != ego_id),
                   key=lambda r: int(r["steamid"]))
    enemies = sorted((r for r in rows if int(r["team_num"]) in (2, 3) and int(r["team_num"]) != team),
                     key=lambda r: int(r["steamid"]))
    # side is on the scoreboard (legit) and changes what a good move is
    obs = {"ego_alive": float(bool(ego["is_alive"])), "ego_is_ct": float(team == 3)}
    for f in EGO_FEATS:
        obs["ego_" + f] = float(ego[f])
    for i in range(N_MATES):
        r = mates[i] if i < len(mates) else None
        obs["mate%d_alive" % i] = float(bool(r["is_alive"])) if r is not None else 0.0
        for f in MATE_FEATS:
            obs["mate%d_%s" % (i, f)] = float(r[f]) if r is not None else 0.0
    obs["enemies_alive"] = float(sum(1 for r in enemies if bool(r["is_alive"])))
    tgt = {}
    for j in range(N_ENEMIES):
        r = enemies[j] if j < len(enemies) else None
        vis = (r is not None and bool(r["is_alive"])
               and enemy_visible(r["approximate_spotted_by"], team_ids))
        obs["enemy%d_vis" % j] = float(vis)
        for f in ENEMY_FEATS:
            obs["enemy%d_%s" % (j, f)] = float(r[f]) if vis else 0.0
        tgt["tgt_enemy%d_alive" % j] = float(bool(r["is_alive"])) if r is not None else 0.0
        for f in ENEMY_FEATS:
            tgt["tgt_enemy%d_%s" % (j, f)] = float(r[f]) if r is not None else 0.0
    return obs, tgt


SIDE = {"T": 2, "CT": 3}

# Column schema. Every output column must fall in exactly one group; anything else
# fails the write. Only obs + act may ever be model inputs. next_* are world-model
# targets; tgt_* are future-derived labels (true enemy state, round outcome, time
# left) and must never be inputs.
META_COLS = ["demo", "tick", "next_tick", "ego", "ego_team", "round_idx"]
FUTURE_LABELS = ["round_won", "ticks_to_end", "terminal", "round_reason"]


def column_groups(columns):
    g = {"meta": [], "obs": [], "act": [], "next": [], "tgt": []}
    for c in columns:
        if c in META_COLS:
            g["meta"].append(c)
        elif c.startswith("tgt_"):
            g["tgt"].append(c)
        elif c.startswith("next_"):
            g["next"].append(c)
        elif c.startswith("act_"):
            g["act"].append(c)
        elif c in FUTURE_LABELS:
            raise AssertionError("LEAK: future label %r must be named tgt_%s" % (c, c))
        elif c.startswith(("ego_", "mate", "enemy", "enemies_")):
            g["obs"].append(c)
        else:
            raise AssertionError("unclassified column %r: must be meta/obs/act/next/tgt" % c)
    return g


def model_inputs(columns):
    """The ONLY columns a model may read as input: current obs + action."""
    g = column_groups(columns)
    return g["obs"] + g["act"]


def round_windows(events):
    """events: rows with ev in {freeze_end, round_end}, tick, winner, reason.
    A live window is [freeze_end, the next round_end]. Dropped: a round_end with no
    winner (voided / restarted round), and a window interrupted by another freeze_end.
    Returns [(start_tick, end_tick, winning_team_num, reason), ...]."""
    fe = sorted(int(t) for t in events.loc[events["ev"] == "freeze_end", "tick"])
    ends = events[events["ev"] == "round_end"].sort_values("tick")
    out = []
    for k, f in enumerate(fe):
        nxt = fe[k + 1] if k + 1 < len(fe) else None
        after = ends[ends["tick"] > f]
        if not len(after):
            continue
        e = after.iloc[0]
        if nxt is not None and int(e["tick"]) > nxt:
            continue
        w = SIDE.get(e["winner"]) if isinstance(e["winner"], str) else None
        if w is None:
            continue
        out.append((f, int(e["tick"]), w, str(e["reason"])))
    return out


def chunk_buttons(light, chunk):
    """light: tick/steamid/team_num/buttons for every tick.
    Returns (ticks, kept, btn) where btn[(chunk_idx, steamid)] = buttons OR'd over the chunk."""
    light = light[light["team_num"].isin([2, 3]) & light["steamid"].notna()]
    ticks = np.sort(light["tick"].unique())
    kept = ticks[::chunk]
    cid = np.searchsorted(ticks, light["tick"].to_numpy()) // chunk
    sid = light["steamid"].to_numpy().astype(np.uint64)
    b = np.nan_to_num(light["buttons"].to_numpy(dtype=np.float64)).astype(np.uint64)
    order = np.lexsort((sid, cid))
    cid, sid, b = cid[order], sid[order], b[order]
    if len(cid) == 0:
        return ticks, kept, {}
    start = np.flatnonzero(np.r_[True, (cid[1:] != cid[:-1]) | (sid[1:] != sid[:-1])])
    ored = np.bitwise_or.reduceat(b, start)
    btn = {(int(c), int(s)): int(v) for c, s, v in zip(cid[start], sid[start], ored)}
    return ticks, kept, btn


def _to_frame(rows):
    f = pd.DataFrame(rows)
    f["act_buttons"] = np.array(f["act_buttons"].tolist(), dtype=np.uint64)
    f["ego"] = np.array(f["ego"].tolist(), dtype=np.uint64)
    fcols = [c for c in f.columns if f[c].dtype == np.float64]
    f[fcols] = f[fcols].astype(np.float32)
    return f


def build_from(sub, ticks, kept, btn, chunk, windows=None, batch_size=20000):
    """sub: full rows for the kept ticks only. Builds transitions in batches."""
    sub = sub[sub["team_num"].isin([2, 3]) & sub["steamid"].notna()]
    by_tick = {int(t): g.to_dict("records") for t, g in sub.groupby("tick", sort=True)}
    step = float(np.median(np.diff(kept))) if len(kept) > 1 else float(chunk)
    if windows:
        w_start = np.array([w[0] for w in windows])
        w_end = [w[1] for w in windows]
    frames, batch = [], []
    for i in range(len(kept) - 1):
        t0, t1 = int(kept[i]), int(kept[i + 1])
        if t1 - t0 > 2 * step or t0 not in by_tick or t1 not in by_tick:
            continue                      # gap / pause in the demo: never bridge it
        lab = None
        if windows:
            w = int(np.searchsorted(w_start, t0, side="right")) - 1
            if w < 0 or t1 > w_end[w]:
                continue                  # not live, or would cross the round end
            nxt = int(kept[i + 2]) if i + 2 < len(kept) else None
            lab = {"round_idx": w + 1, "tgt_ticks_to_end": w_end[w] - t0,
                   "tgt_terminal": float(nxt is None or nxt > w_end[w]),
                   "tgt_round_reason": windows[w][3], "_win": windows[w][2]}
        rows0, rows1 = by_tick[t0], by_tick[t1]
        for ego in rows0:
            if not bool(ego["is_alive"]):
                continue
            sid = int(ego["steamid"])
            s0, s1 = snapshot(rows0, sid), snapshot(rows1, sid)
            if s0 is None or s1 is None:
                continue
            obs0, _ = s0
            obs1, tgt1 = s1
            row = {"tick": t0, "next_tick": t1, "ego": sid, "ego_team": int(ego["team_num"])}
            row.update(obs0)
            row["act_buttons"] = btn.get((i, sid), 0)
            row["act_dyaw"] = wrap_deg(obs1["ego_yaw"] - obs0["ego_yaw"])
            row["act_dpitch"] = obs1["ego_pitch"] - obs0["ego_pitch"]
            for k, v in obs1.items():
                row["next_" + k] = v
            row.update(tgt1)
            if lab is not None:
                row.update({k: v for k, v in lab.items() if k != "_win"})
                row["tgt_round_won"] = float(int(ego["team_num"]) == lab["_win"])
            batch.append(row)
            if len(batch) >= batch_size:
                frames.append(_to_frame(batch))
                batch = []
    if batch:
        frames.append(_to_frame(batch))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_transitions(df, chunk, windows=None):
    """In-memory path (tests, small inputs)."""
    ticks, kept, btn = chunk_buttons(df[["tick", "steamid", "team_num", "buttons"]], chunk)
    if len(ticks) < chunk + 1:
        return pd.DataFrame()
    return build_from(df[df["tick"].isin(kept)], ticks, kept, btn, chunk, windows)


def assert_no_leak(res):
    """Hard checks: (1) every column is in the schema and no future label is
    unprefixed; (2) model inputs contain no next_/tgt_/meta columns; (3) a hidden
    enemy carries no position in obs or next-obs."""
    groups = column_groups(res.columns)
    bad_in = [c for c in model_inputs(res.columns) if c.startswith(("next_", "tgt_")) or c in META_COLS]
    if bad_in:
        raise AssertionError("LEAK: non-input columns in model inputs: %s" % bad_in)
    if not groups["obs"] or not groups["act"]:
        raise AssertionError("schema: no obs or act columns found")
    for prefix in ("", "next_"):
        for j in range(N_ENEMIES):
            hidden = res[prefix + "enemy%d_vis" % j] == 0
            for f in ENEMY_FEATS:
                col = prefix + "enemy%d_%s" % (j, f)
                bad = int((res.loc[hidden, col] != 0).sum())
                if bad:
                    raise AssertionError("LEAK: %d hidden rows carry %s" % (bad, col))
    if any(c.startswith(("enemy", "next_enemy")) and c.endswith("health") for c in res.columns):
        raise AssertionError("LEAK: enemy health present in observations")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ticks", help="per-tick parquet from parse_demo.py (ideally --rate 1)")
    ap.add_argument("out", nargs="?", help="output transitions parquet")
    ap.add_argument("--chunk", type=int, default=8, help="ticks per decision step (default 8)")
    ap.add_argument("--events", help="round-events sidecar (default: <ticks>.events.parquet)")
    ap.add_argument("--demo-id", help="match id stored in the demo column (default: file name)")
    ap.add_argument("--no-rounds", action="store_true",
                    help="allow transitions across round breaks (no round labels)")
    args = ap.parse_args()
    if args.chunk < 1:
        sys.exit("--chunk must be >= 1")
    import pyarrow.parquet as pq
    have = set(pq.read_schema(args.ticks).names)
    missing = [c for c in REQUIRED if c not in have]
    if missing:
        sys.exit("input lacks required columns %s -- re-run parse_demo.py" % missing)
    # pass 1: light numeric columns for every tick -> decision ticks + chunk button-OR
    light = pd.read_parquet(args.ticks, columns=["tick", "steamid", "team_num", "buttons"])
    ticks, kept, btn = chunk_buttons(light, args.chunk)
    del light
    if len(ticks) < args.chunk + 1:
        sys.exit("demo too short for --chunk %d" % args.chunk)
    # pass 2: heavy columns (incl. spotted lists) only for the decision ticks
    sub = pd.read_parquet(args.ticks, columns=REQUIRED,
                          filters=[("tick", "in", [int(t) for t in kept])])
    windows = None
    if not args.no_rounds:
        ev_path = args.events or os.path.splitext(args.ticks)[0] + ".events.parquet"
        if not os.path.exists(ev_path):
            sys.exit("no round events at %s -- re-run parse_demo.py (it writes them), "
                     "or pass --no-rounds to allow transitions across round breaks" % ev_path)
        windows = round_windows(pd.read_parquet(ev_path))
        if not windows:
            sys.exit("round events parsed but no live round windows found")
    res = build_from(sub, ticks, kept, btn, args.chunk, windows)
    if not len(res):
        sys.exit("no transitions produced")
    res.insert(0, "demo", args.demo_id or os.path.basename(args.ticks).split(".")[0])
    assert_no_leak(res)
    out = args.out or args.ticks.replace(".parquet", "") + ".transitions.parquet"
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pa.Table.from_pandas(res, preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta[b"qrius.column_groups"] = json.dumps(column_groups(res.columns)).encode()
    meta[b"qrius.model_inputs"] = json.dumps(model_inputs(res.columns)).encode()
    pq.write_table(table.replace_schema_metadata(meta), out)
    vis = [float(res["enemy%d_vis" % j].mean()) for j in range(N_ENEMIES)]
    print("wrote %s: %d transitions, %d egos, %d steps, %d cols"
          % (out, len(res), res["ego"].nunique(), res["tick"].nunique(), res.shape[1]))
    print("enemy visible rate per slot:", ["%.4f" % v for v in vis])
    print("leak check: PASS")
    if windows:
        by_side = res.groupby("ego_team")["tgt_round_won"].mean().round(3).to_dict()
        print("rounds: %d live windows, %d used | round_won rate by side %s | terminal steps %d"
              % (len(windows), res["round_idx"].nunique(), by_side, int(res["tgt_terminal"].sum())))
    g = column_groups(res.columns)
    print("schema: %s | model inputs = obs + act = %d cols" % (
          {k: len(v) for k, v in g.items()}, len(model_inputs(res.columns))))


if __name__ == "__main__":
    main()
