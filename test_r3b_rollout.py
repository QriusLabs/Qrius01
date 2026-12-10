"""Tests for r3b_rollout.chain_starts. Run: python3 test_r3b_rollout.py"""
import numpy as np
import pandas as pd

from r3b_rollout import chain_starts


def test_chains_are_contiguous_same_ego_same_round():
    df = pd.DataFrame({
        "ego":       [1, 1, 1, 1, 1, 1, 2, 2, 2],
        "round_idx": [1, 1, 1, 2, 2, 2, 1, 1, 1],
        "tick":      [0, 8, 16, 24, 32, 40, 0, 8, 24]})   # ego 2 has a gap (8 -> 24)
    s = chain_starts(df, step=8, H=2, limit=0, rng=np.random.default_rng(0))
    assert list(s) == [0, 3]          # 0..2 (round 1) and 3..5 (round 2); none cross the round
                                      # change at 2->3, none in ego 2's gapped run


if __name__ == "__main__":
    test_chains_are_contiguous_same_ego_same_round()
    print("ok  test_chains_are_contiguous_same_ego_same_round\nALL TESTS PASS")
