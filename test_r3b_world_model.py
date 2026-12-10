"""Tests for r3b_world_model.py. Run: python3 test_r3b_world_model.py"""
import numpy as np
import pandas as pd

from r3b_world_model import (MLP, TEST_ROUNDS, VAL_ROUNDS, add_history, features,
                             history_cols, split_rounds, split_units, target_weights,
                             targets, wmse)


def _mse(m, x, y):
    return float(np.mean((m.forward(x)[0] - y) ** 2))


def test_gradients_match_numerical():
    m = MLP([5, 7, 6, 3], seed=1)
    m.W = [w.astype(np.float64) for w in m.W]
    m.b = [b.astype(np.float64) + 0.1 for b in m.b]
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((9, 5)), rng.standard_normal((9, 3))
    _, gW, gb = m.grads(x, y)
    eps = 1e-6
    for li in range(3):
        for i, j in ((0, 0), (1, 2)):
            w = m.W[li]
            old = w[i, j]
            w[i, j] = old + eps
            lp = _mse(m, x, y)
            w[i, j] = old - eps
            lm = _mse(m, x, y)
            w[i, j] = old
            num = (lp - lm) / (2 * eps)
            assert abs(num - gW[li][i, j]) < 1e-6 * max(1.0, abs(num)), (li, i, j, num, gW[li][i, j])
        b = m.b[li]
        old = b[0]
        b[0] = old + eps
        lp = _mse(m, x, y)
        b[0] = old - eps
        lm = _mse(m, x, y)
        b[0] = old
        assert abs((lp - lm) / (2 * eps) - gb[li][0]) < 1e-6


def test_split_is_by_whole_round_and_disjoint():
    sp = split_rounds(np.arange(1, 21))
    r = np.arange(1, 21)
    assert set(r[sp["test"]]) == set(TEST_ROUNDS) and set(r[sp["val"]]) == set(VAL_ROUNDS)
    assert not (sp["train"] & sp["test"]).any() and not (sp["train"] & sp["val"]).any()
    assert (sp["train"] | sp["val"] | sp["test"]).all()


def test_history_never_crosses_rounds():
    base = {"ego": [1, 1, 1, 1], "round_idx": [1, 1, 2, 2], "tick": [0, 8, 100, 108]}
    for c in history_cols():
        base[c] = [0.0, 1.0, 5.0, 7.0]
    df, hist = add_history(pd.DataFrame(base), step=8)
    assert list(hist["hist_ok"]) == [0, 1, 0, 1]          # first step of each round has no past
    assert list(hist["hist_d_ego_X"]) == [0, 1, 0, 2]      # 5 - 1 is never computed


def test_features_never_read_future_columns():
    df = pd.DataFrame({"ego_X": [1.0, 2.0], "ego_yaw": [10.0, -170.0],
                       "act_buttons": np.array([1, 3], dtype=np.uint64), "act_dyaw": [5.0, -5.0],
                       "next_ego_X": [np.nan, np.nan], "tgt_enemy0_X": [np.nan, np.nan]})
    hist = pd.DataFrame({"hist_ok": [0.0, 1.0]})
    X, names = features(df, hist, ["ego_X", "ego_yaw", "act_buttons", "act_dyaw"], [0, 1], True)
    assert np.isfinite(X).all()                            # NaN futures never reach the input
    assert not any(n.startswith(("next_", "tgt_")) for n in names)
    X0, names0 = features(df, hist, ["ego_X", "ego_yaw", "act_buttons", "act_dyaw"], [0, 1], False)
    assert not any(n.startswith(("act_", "btn")) for n in names0)   # no-action ablation is clean


def test_yaw_target_wraps():
    df = pd.DataFrame({"ego_yaw": [170.0], "next_ego_yaw": [-170.0]})
    assert abs(float(targets(df, ["ego_yaw"])[0, 0]) - 20.0) < 1e-5


def test_history_never_links_across_matches():
    base = {"demo": ["a", "a", "b", "b"], "ego": [1] * 4, "round_idx": [1] * 4, "tick": [0, 8, 16, 24]}
    for c in history_cols():
        base[c] = [0.0, 1.0, 5.0, 7.0]
    df, hist = add_history(pd.DataFrame(base), step=8)
    assert list(hist["hist_ok"]) == [0, 1, 0, 1]          # match b's first step has no past
    assert list(hist["hist_d_ego_X"]) == [0, 1, 0, 2]


def test_many_demos_hold_out_whole_matches_deterministically():
    demos = ["m%02d" % i for i in range(10)]
    df = pd.DataFrame({"demo": [d for d in demos for _ in range(3)], "round_idx": [1, 2, 3] * 10})
    sp, unit, ids = split_units(df)
    sp2, _, _ = split_units(df.iloc[::-1].reset_index(drop=True))
    assert unit == "demo" and sp["test"].any() and sp["val"].any() and sp["train"].any()
    for k in ("train", "val", "test"):                     # no match is split across sets
        inside = set(df["demo"][sp[k]])
        others = set(df["demo"][~sp[k]])
        assert not inside & others
    assert set(df["demo"][sp["test"]]) == set(df.iloc[::-1].reset_index(drop=True)["demo"][sp2["test"]])


def test_enemy_position_scored_only_while_visible_both_steps():
    df = pd.DataFrame({"enemy0_vis": [1.0, 1.0, 0.0, 0.0], "next_enemy0_vis": [1.0, 0.0, 1.0, 0.0],
                       "enemy0_X": [5.0, 5.0, 0.0, 0.0], "ego_X": [0.0] * 4})
    W = target_weights(df, ["enemy0_X", "ego_X", "enemy0_vis"])
    assert list(W[:, 0]) == [1, 0, 0, 0]        # only visible -> visible is a real motion target
    assert (W[:, 1:] == 1).all()                # everything else always scored


def test_weighted_gradients_match_numerical():
    m = MLP([4, 6, 3], seed=2)
    m.W = [w.astype(np.float64) for w in m.W]
    m.b = [b.astype(np.float64) + 0.1 for b in m.b]
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal((7, 4)), rng.standard_normal((7, 3))
    w = (rng.random((7, 3)) > 0.4).astype(np.float64)
    _, gW, _ = m.grads(x, y, w)
    def L():
        return float(np.sum(w * (m.forward(x)[0] - y) ** 2) / w.sum())
    for li in range(2):
        old = m.W[li][1, 1]
        m.W[li][1, 1] = old + 1e-6; lp = L()
        m.W[li][1, 1] = old - 1e-6; lm = L()
        m.W[li][1, 1] = old
        assert abs((lp - lm) / 2e-6 - gW[li][1, 1]) < 1e-6
    assert np.isnan(wmse(np.zeros((2, 1)), np.ones((2, 1)), np.zeros((2, 1)), [0]))


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok ", name)
    print("ALL TESTS PASS")
