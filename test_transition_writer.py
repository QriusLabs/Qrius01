"""Tests for the radar masking + action logic. Run: python3 test_transition_writer.py"""
import numpy as np
import pandas as pd

from transition_writer import (assert_no_leak, build_transitions, column_groups, enemy_visible,
                               model_inputs, round_windows, snapshot, wrap_deg)


def rec(t, sid, team, x, alive=True, spotted=(), yaw=0.0, pitch=0.0, btn=0, hp=100):
    return dict(tick=t, steamid=sid, team_num=team, X=float(x), Y=0.0, Z=0.0,
                pitch=float(pitch), yaw=float(yaw), health=hp, is_alive=alive,
                buttons=btn, approximate_spotted_by=list(spotted))


def test_intersection():
    team = {1, 2}
    assert enemy_visible([2], team)
    assert not enemy_visible([], team)
    assert not enemy_visible([12], team)      # spotted only by its own side: not on our radar
    assert enemy_visible(np.array([7, 1], dtype=np.uint64), team)
    assert not enemy_visible(None, team)


def test_wrap():
    assert abs(wrap_deg(-170 - 170) - 20) < 1e-9
    assert abs(wrap_deg(170 - (-170)) + 20) < 1e-9


def test_snapshot_masks_hidden_and_keeps_targets():
    rows = [rec(0, 1, 2, 0), rec(0, 2, 2, 1),
            rec(0, 10, 3, 500, spotted=[2]),   # seen by teammate 2 -> visible
            rec(0, 11, 3, 600, spotted=[]),    # unseen -> hidden
            rec(0, 12, 3, 700, spotted=[13]),  # seen only by its own team -> hidden
            rec(0, 13, 3, 800)]
    obs, tgt = snapshot(rows, 1)
    assert obs["enemy0_vis"] == 1 and obs["enemy0_X"] == 500
    assert obs["enemy1_vis"] == 0 and obs["enemy1_X"] == 0
    assert obs["enemy2_vis"] == 0 and obs["enemy2_X"] == 0
    assert tgt["tgt_enemy1_X"] == 600 and tgt["tgt_enemy2_X"] == 700   # truth only in targets
    assert not any(k.startswith("enemy") and k.endswith("health") for k in obs)
    assert obs["enemies_alive"] == 4
    assert obs["ego_is_ct"] == 0.0                      # ego 1 is on team 2 (T)
    assert snapshot(rows, 10)[0]["ego_is_ct"] == 1.0    # ego 10 is on team 3 (CT)


def test_end_to_end_chunk_and_action():
    yaws = [170.0, 175.0, -170.0, -165.0]          # crosses the +-180 seam
    rows = []
    for t in range(4):
        rows += [rec(t, 1, 2, t, yaw=yaws[t], pitch=t, btn=(1 << t)),
                 rec(t, 10, 3, 900, spotted=[1] if t == 0 else [])]
    res = build_transitions(pd.DataFrame(rows), chunk=2)
    e = res[res["ego"] == 1].reset_index(drop=True)
    assert list(e["tick"]) == [0]                      # kept ticks 0, 2 -> one step
    assert int(e.loc[0, "act_buttons"]) == (1 | 2)     # OR over ticks 0 and 1
    assert abs(e.loc[0, "act_dyaw"] - 20) < 1e-4       # 170 -> -170 wraps to +20
    assert e.loc[0, "enemy0_vis"] == 1 and e.loc[0, "next_enemy0_vis"] == 0
    assert e.loc[0, "next_enemy0_X"] == 0 and e.loc[0, "tgt_enemy0_X"] == 900
    assert_no_leak(res)


def test_leak_check_fires():
    rows = [rec(t, 1, 2, 0) for t in range(3)] + [rec(t, 10, 3, 900) for t in range(3)]
    res = build_transitions(pd.DataFrame(rows), chunk=1)
    res.loc[0, "enemy0_X"] = 123.0                     # plant a leak
    try:
        assert_no_leak(res)
    except AssertionError:
        return
    raise AssertionError("leak check did not fire")


def test_round_windows_pairs_and_drops_voided():
    ev = pd.DataFrame([
        dict(ev="round_end", tick=0, winner=None, reason=None),           # pre-match junk
        dict(ev="freeze_end", tick=100, winner=None, reason=None),
        dict(ev="round_end", tick=200, winner="T", reason="ct_killed"),
        dict(ev="round_end", tick=350, winner=None, reason=None),         # voided restart
        dict(ev="freeze_end", tick=400, winner=None, reason=None),
        dict(ev="round_end", tick=500, winner="CT", reason="bomb_defused"),
    ])
    w = round_windows(ev)
    assert [(a, b, c) for a, b, c, _ in w] == [(100, 200, 2), (400, 500, 3)]


def test_segmentation_never_crosses_rounds():
    rows = []
    for t in range(30):
        rows += [rec(t, 1, 2, t), rec(t, 10, 3, 900)]
    windows = [(2, 12, 2, "x"), (16, 27, 3, "y")]
    res = build_transitions(pd.DataFrame(rows), chunk=2, windows=windows)
    assert len(res)
    for _, r in res.iterrows():
        inside = [w for w in windows if w[0] <= r["tick"] <= w[1]]
        assert len(inside) == 1 and r["next_tick"] <= inside[0][1]   # never spans a round end
    assert set(res.loc[res["round_idx"] == 1, "tick"]) == {2, 4, 6, 8, 10}
    assert (res[(res["ego"] == 1) & (res["round_idx"] == 1)]["tgt_round_won"] == 1).all()
    assert (res[(res["ego"] == 10) & (res["round_idx"] == 1)]["tgt_round_won"] == 0).all()
    last = res[(res["ego"] == 1) & (res["round_idx"] == 1)].sort_values("tick").iloc[-1]
    assert last["tgt_terminal"] == 1 and last["tgt_ticks_to_end"] == 2
    assert_no_leak(res)
    inputs = set(model_inputs(res.columns))
    assert not any(c.startswith(("next_", "tgt_")) for c in inputs)
    assert not inputs & {"tick", "next_tick", "ego", "ego_team", "round_idx"}
    assert {"act_buttons", "act_dyaw", "act_dpitch", "ego_X", "enemy0_vis", "ego_is_ct"} <= inputs
    assert "ego_team" not in inputs                     # raw team id stays bookkeeping-only


def test_schema_rejects_unprefixed_future_labels_and_unknown_columns():
    for bad in ("round_won", "ticks_to_end", "terminal", "round_reason", "mystery_col"):
        try:
            column_groups(["ego_X", "act_buttons", bad])
        except AssertionError:
            continue
        raise AssertionError("schema accepted %r" % bad)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok ", name)
    print("ALL TESTS PASS")
