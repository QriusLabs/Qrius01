"""Tests for parse_demo.pack_buttons. Run: python3 test_parse_demo.py"""
import numpy as np
import pandas as pd

from parse_demo import BUTTON_BITS, pack_buttons


def test_pack_buttons_fixed_order_and_nulls():
    rows = {n: [False, False, None] for n in BUTTON_BITS}
    rows["FORWARD"] = [True, False, None]
    rows["FIRE"] = [True, True, None]
    rows["RELOAD"] = [False, True, None]
    out = pack_buttons(pd.DataFrame(rows))
    assert list(out.columns) == ["buttons"] and out["buttons"].dtype == np.uint64
    i_fwd, i_fire, i_rel = BUTTON_BITS.index("FORWARD"), BUTTON_BITS.index("FIRE"), BUTTON_BITS.index("RELOAD")
    assert int(out["buttons"][0]) == (1 << i_fwd) | (1 << i_fire)
    assert int(out["buttons"][1]) == (1 << i_fire) | (1 << i_rel)
    assert int(out["buttons"][2]) == 0                        # empty slot -> no buttons


def test_bit_order_is_frozen():
    assert BUTTON_BITS == ["FORWARD", "BACK", "LEFT", "RIGHT", "JUMP", "DUCK", "is_walking",
                           "FIRE", "RIGHTCLICK", "USE", "RELOAD"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok ", name)
    print("ALL TESTS PASS")
