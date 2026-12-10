#!/usr/bin/env python3
"""Parse a CS2 demo into per-tick game state (R3a).

Uses demoparser2 (Rust-backed, pip install demoparser2). Runs on macOS.

Run PROBE first: it parses a short window and HARD-FAILS if any required
property is missing for this demo build, so a renamed prop can never
silently produce an incomplete (and, for the spotted mask, leaked) dataset.

    pip install demoparser2 pyarrow
    python parse_demo.py --probe data/<match>.dem            # verify required props, else exit 1
    python parse_demo.py data/<match>.dem data/<match>.parquet --rate 8

Output: one row per (tick, player) with position, view angles, health,
team, alive, a uint64 'buttons' mask packed from named button states in the fixed
BUTTON_BITS order (see below), and the spotted mask. Mouse movement is
NOT in a demo; the aim deltas (dyaw/dpitch) and the spotted-mask MASKING
are built downstream in the transition writer, which needs these columns to
exist -- which is why they are hard requirements here.
"""
import argparse, os, re, sys

# Required: a missing one is a HARD ERROR (never silently dropped).
# m_bSpottedByMask is required because the downstream masking depends on it;
# dropping it silently would yield an UNMASKED (leaked) dataset.
REQUIRED_PROPS = [
    "X", "Y", "Z",            # position
    "pitch", "yaw",           # view angles (aim deltas derived downstream)
    "health", "team_num", "is_alive",
    # the action: named button states, packed into our own "buttons" mask below.
    # (demoparser2's raw "buttons" field is missing on newer CS2 builds, e.g. patch 14174)
    "FORWARD", "BACK", "LEFT", "RIGHT", "JUMP", "DUCK", "is_walking",
    "FIRE", "RIGHTCLICK", "USE", "RELOAD",
    "approximate_spotted_by", # demoparser2 name for m_bSpottedByMask -> radar mask (see NOTE)
]
# Fixed bit order of our button mask -- identical on every CS2 build. Never reorder:
# every transitions file ever written depends on it.
BUTTON_BITS = ["FORWARD", "BACK", "LEFT", "RIGHT", "JUMP", "DUCK", "is_walking",
               "FIRE", "RIGHTCLICK", "USE", "RELOAD"]


def pack_buttons(df):
    """Replace the named button columns with one uint64 'buttons' mask (bit i = BUTTON_BITS[i])."""
    import numpy as np
    mask = np.zeros(len(df), dtype=np.uint64)
    for i, name in enumerate(BUTTON_BITS):
        on = df[name].astype("boolean").fillna(False).to_numpy(dtype=bool)
        mask |= on.astype(np.uint64) << np.uint64(i)
    df = df.drop(columns=BUTTON_BITS)
    df["buttons"] = mask
    return df


# Optional extras: dropped with a warning if this build lacks them.
OPTIONAL_PROPS = ["armor_value", "active_weapon"]

# NOTE on the spotted mask:
#  * NAME: demoparser2 exposes the m_bSpottedByMask bitfield under the alias
#    "approximate_spotted_by" (confirmed from its field table). The plain
#    "spotted" alias is only m_bSpotted -- a single bool, NOT the per-slot mask.
#    Still re-confirm on the first --probe in case names shift across builds.
#  * SEMANTICS: RADAR-level visibility -- a bit is set for each player who can
#    see this entity. Radar knowledge = "any of MY teammates sees them", which
#    is legitimate player knowledge. Own line-of-sight-only would need a
#    separate FOV/raycast check.
#  * FORMAT: demoparser2 decodes this to a LIST of spotter steamids per row
#    (object dtype), NOT a raw bitfield. Radar masking is therefore a set
#    intersection -- an enemy is visible to the controlled player iff its
#    spotter-list shares a steamid with the player's team. That logic gets a test.


def parse_with_policy(parser, ticks=None):
    """Parse REQUIRED+OPTIONAL. Drop only optionals; collect any missing
    required. Returns (df_or_None, dropped_optional, missing_required)."""
    props = REQUIRED_PROPS + OPTIONAL_PROPS
    dropped_optional, missing_required = [], []
    df = None
    while props:
        try:
            if ticks is not None:
                df = parser.parse_ticks(props, ticks=ticks)
            else:
                df = parser.parse_ticks(props)
            break
        except TypeError:
            # this demoparser2 build has no ticks= kwarg; parse all instead
            if ticks is not None:
                ticks = None
                continue
            raise
        except Exception as e:
            # match a whole prop name, longest first (so "X" can't shadow)
            bad = next((p for p in sorted(props, key=len, reverse=True)
                        if re.search(rf"\b{re.escape(p)}\b", str(e))), None)
            if bad is None:
                sys.exit(f"parse failed, not a single-prop issue: {e}\n"
                         f"Run --probe to see what this build exposes.")
            props.remove(bad)
            (missing_required if bad in REQUIRED_PROPS else dropped_optional).append(bad)
    if df is not None:
        missing_required += [p for p in REQUIRED_PROPS
                             if p not in df.columns and p not in missing_required]
    return df, dropped_optional, missing_required


def write_round_events(parser, path):
    """Sidecar for transition_writer.py: freeze_end ticks + round_end (tick, winner, reason)."""
    import pandas as pd
    try:
        fe = parser.parse_event("round_freeze_end")
        re_ = parser.parse_event("round_end")
    except Exception as e:
        sys.exit("could not parse round events: %s" % e)
    ev = pd.concat([
        pd.DataFrame({"ev": "freeze_end", "tick": fe["tick"], "winner": None, "reason": None}),
        pd.DataFrame({"ev": "round_end", "tick": re_["tick"],
                      "winner": re_["winner"], "reason": re_["reason"]}),
    ], ignore_index=True).sort_values("tick")
    ev.to_parquet(path, index=False)
    print("wrote %s: %d freeze_end, %d round_end" % (path, len(fe), len(re_)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("demo", help="path to a .dem file")
    ap.add_argument("out", nargs="?", help="output .parquet path")
    ap.add_argument("--probe", action="store_true",
                    help="verify required props on a short window, then exit (1 if any missing)")
    ap.add_argument("--rate", type=int, default=8,
                    help="keep every Nth parsed tick (decimate to planning rate; default 8)")
    args = ap.parse_args()

    if args.rate < 1:
        sys.exit("--rate must be >= 1")

    try:
        from demoparser2 import DemoParser
    except ImportError:
        sys.exit("demoparser2 not installed. Run: pip install demoparser2 pyarrow")

    parser = DemoParser(args.demo)

    if args.probe:
        try:
            print("== header ==", parser.parse_header())
        except Exception as e:
            print("header error:", e)
        # Parse a short window (~5s at 64 tick) and CHECK the required list.
        df, dropped, missing = parse_with_policy(parser, ticks=list(range(0, 320)))
        if df is None or len(df) == 0:
            # window empty (warmup / odd numbering) -> fall back to full parse
            df, dropped, missing = parse_with_policy(parser)
        if dropped:
            print("optional props not in this build (droppable):", dropped)
        if missing:
            sys.exit(f"MISSING REQUIRED PROPS for this build: {missing}\n"
                     f"Fix the names in REQUIRED_PROPS before parsing -- a missing "
                     f"approximate_spotted_by would silently produce an UNMASKED dataset.")
        print("required props all present:", REQUIRED_PROPS)
        try:
            n_fe = len(parser.parse_event("round_freeze_end"))
            ends = parser.parse_event("round_end")
            if "winner" not in ends.columns or n_fe == 0:
                raise ValueError("round_end has no winner column or no freeze_end events")
        except Exception as e:
            sys.exit("round events unusable for segmentation: %s" % e)
        print("round events OK: %d freeze_end, %d round_end" % (n_fe, len(ends)))
        print("probe OK -- safe to parse.")
        return

    out = args.out or (args.demo.rsplit(".", 1)[0] + ".parquet")
    df, dropped, missing = parse_with_policy(parser)
    if missing:
        sys.exit(f"refusing to write: missing required props {missing}. Run --probe.")
    if dropped:
        print("optional props dropped (not in this build):", dropped)
    if df is None or len(df) == 0:
        sys.exit("no rows parsed; run --probe")

    # Decimate to the planning rate: keep every Nth distinct tick.
    # NOTE: this thins ROWS after parse_ticks already loaded every tick -- it
    # saves disk, not memory. For bulk parsing, pass a decimated tick list into
    # parse_ticks (derive the range from the header) so memory scales too.
    if args.rate > 1:
        keep = set(sorted(df["tick"].unique())[::args.rate])
        df = df[df["tick"].isin(keep)]

    df = pack_buttons(df)
    df.to_parquet(out)
    write_round_events(parser, os.path.splitext(out)[0] + ".events.parquet")
    print(f"wrote {out}: {len(df):,} rows, {df['tick'].nunique():,} ticks "
          f"(every {args.rate} ticks), cols={list(df.columns)}")
    print(df.head())


if __name__ == "__main__":
    main()
