#!/usr/bin/env python3
"""Parse a CS2 pro demo into per-tick game state (R3a).

Uses demoparser2 (Rust-backed, pip install demoparser2). Runs on macOS.

First run PROBE to see the real property names for your demo version, then
parse. Do not trust the prop list below blindly -- names can shift across
CS2 builds (lesson: verify before you quote).

    pip install demoparser2 pyarrow
    python parse_demo.py --probe data/<match>.dem          # list available props/events
    python parse_demo.py data/<match>.dem data/<match>.parquet

Output: one row per (tick, player) with position, view angles, health,
team, active weapon, and the raw button mask. Mouse movement is NOT in a
demo; reconstruct it from yaw/pitch deltas downstream.
"""
import argparse, sys

CORE_PROPS = [
    "X", "Y", "Z",            # position
    "pitch", "yaw",           # view angles (mouse is derived from deltas)
    "health", "armor_value",
    "team_num", "is_alive",
    "active_weapon",
    "m_nButtonDownMaskPrev",  # raw button mask (fire, move, jump, etc.)
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("demo", help="path to a .dem file")
    ap.add_argument("out", nargs="?", help="output .parquet path")
    ap.add_argument("--probe", action="store_true",
                    help="print available tick-props and events, then exit")
    args = ap.parse_args()

    try:
        from demoparser2 import DemoParser
    except ImportError:
        sys.exit("demoparser2 not installed. Run: pip install demoparser2 pyarrow")

    parser = DemoParser(args.demo)

    if args.probe:
        # Surface what this demo actually exposes before committing a prop list.
        try:
            print("== header ==", parser.parse_header())
        except Exception as e:
            print("header error:", e)
        try:
            print("== event list ==", parser.list_game_events())
        except Exception as e:
            print("event list error:", e)
        print("\nNow confirm CORE_PROPS names against the above, then parse.")
        return

    out = args.out or (args.demo.rsplit(".", 1)[0] + ".parquet")
    # Parse tick by tick; drop any prop this build doesn't expose instead of crashing.
    props, df = list(CORE_PROPS), None
    while props:
        try:
            df = parser.parse_ticks(props)
            break
        except Exception as e:
            msg = str(e)
            dropped = next((p for p in props if p in msg), None)
            if not dropped:
                sys.exit(f"parse failed, not a single-prop issue: {e}\n"
                         f"Run --probe to see valid names.")
            props.remove(dropped)
            print(f"dropping unsupported prop: {dropped}")
    if df is None:
        sys.exit("no usable props; run --probe")

    df.to_parquet(out)
    print(f"wrote {out}: {len(df):,} rows, {df['tick'].nunique():,} ticks, "
          f"cols={list(df.columns)}")
    print(df.head())

if __name__ == "__main__":
    main()
