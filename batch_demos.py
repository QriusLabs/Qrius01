#!/usr/bin/env python3
"""Batch R3a over many demos: extract -> probe -> parse -> transitions. Resumable.

Sources: .dem files, folders, or archives (.rar .zip .7z .gz ...) read through
libarchive in ONE streaming pass -- each .dem inside an archive (every map of a
BO3/BO5) is processed as it is read. Non-CS2 demos (CS:GO's HL2DEMO) are rejected
from their first 8 bytes. Heavy intermediates (the ~600 MB .dem, the per-tick
parquet) live in scratch and are deleted per map; only <id>.transitions.parquet
lands in --out. manifest.csv records every demo (ok / failed + why); re-running
skips demos already done. --max-seconds stops starting new maps after a budget,
so a long batch can run in short slices.

    python3 batch_demos.py ~/Downloads/*2025*.rar data/raw/ --out data/demos [--max-seconds 90]
Python 3.9 compatible; needs demoparser2, pyarrow, and libarchive-c for archives.
Assumes one batch at a time (it clears stale scratch from interrupted runs).
"""
import argparse
import csv
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHIVES = (".rar", ".zip", ".7z", ".tar", ".gz", ".tgz", ".bz2", ".xz")
FIELDS = ["id", "source", "member", "map", "status", "rounds", "transitions", "seconds", "note"]


def demo_id(name):
    stem = re.sub(r"\.dem$", "", os.path.basename(name), flags=re.I)
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem)[:120]


def check_magic(head):
    """CS2 demos start with PBDEMS2; CS:GO (Source 1, pre-Sept-2023) with HL2DEMO."""
    if head.startswith(b"HL2DEMO"):
        raise RuntimeError("CS:GO demo (HL2DEMO, pre-Sept-2023) -- R3 needs CS2 demos (PBDEMS2)")
    if not head.startswith(b"PBDEMS2"):
        raise RuntimeError("not a CS2 demo (file starts %r)" % head)


def same_download(name):
    """'x (1).rar' and 'x.rar' are the same download (browser re-download)."""
    return re.sub(r" \(\d+\)(?=\.[^.]+$)", "", os.path.basename(name))


def expand(paths):
    for p in paths:
        p = os.path.expanduser(p)
        if os.path.isdir(p):
            for f in sorted(os.listdir(p)):
                for x in expand([os.path.join(p, f)]):
                    yield x
        else:
            yield p


def write_entry(entry, dest):
    with open(dest, "wb") as f:
        first = True
        for b in entry.get_blocks():
            if first:
                check_magic(bytes(b[:8]))         # abort before writing a non-CS2 demo
                first = False
            f.write(b)


def run(args):
    r = subprocess.run([sys.executable] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       universal_newlines=True)
    if r.returncode:
        lines = [l for l in r.stdout.strip().splitlines() if l.strip()]
        key = [l for l in lines if l.startswith(("MISSING", "refusing", "round events", "no ", "LEAK"))]
        raise RuntimeError(((key or lines[-1:]) or ["exit %d" % r.returncode])[0][:300])
    return r.stdout


class Batch(object):
    def __init__(self, args):
        self.args = args
        os.makedirs(args.out, exist_ok=True)
        self.manifest = os.path.join(args.out, "manifest.csv")
        self.done, self.done_src = set(), {}
        if os.path.exists(self.manifest):
            with open(self.manifest) as f:
                for r in csv.DictReader(f):
                    if r["status"] == "ok":
                        self.done.add(r["id"])
                        self.done_src[r["id"]] = same_download(r["source"])
        new = not os.path.exists(self.manifest)
        self.mf = open(self.manifest, "a", newline="")
        self.w = csv.DictWriter(self.mf, fieldnames=FIELDS)
        if new:
            self.w.writeheader()
        for stale in glob.glob(os.path.join(tempfile.gettempdir(), "qrius_batch_*")):
            shutil.rmtree(stale, ignore_errors=True)
        self.scratch = tempfile.mkdtemp(prefix="qrius_batch_")
        self.t0 = time.time()
        self.ok = self.fail = self.skip = 0

    def out_of_time(self):
        return self.args.max_seconds > 0 and time.time() - self.t0 > self.args.max_seconds

    def is_done(self, did):
        return not self.args.force and did in self.done and os.path.exists(os.path.join(self.args.out, did + ".transitions.parquet"))

    def one(self, did, src, member, entry=None):
        out = os.path.join(self.args.out, did + ".transitions.parquet")
        row = {"id": did, "source": os.path.basename(src), "member": member, "map": "",
               "status": "failed", "rounds": "", "transitions": "", "seconds": "", "note": ""}
        t0 = time.time()
        dem = os.path.join(self.scratch, did + ".dem") if entry is not None else src
        ticks = os.path.join(self.scratch, did + ".ticks.parquet")
        try:
            if shutil.disk_usage(self.scratch).free < self.args.min_free_gb * 1e9:
                raise RuntimeError("less than %.1f GB free in scratch" % self.args.min_free_gb)
            if entry is not None:
                write_entry(entry, dem)
            else:
                with open(dem, "rb") as fh:
                    check_magic(fh.read(8))
            probe = run([os.path.join(HERE, "parse_demo.py"), "--probe", dem])
            m = re.search(r"'map_name': '([^']+)'", probe)
            row["map"] = m.group(1) if m else ""
            run([os.path.join(HERE, "parse_demo.py"), dem, ticks, "--rate", "1"])
            wout = run([os.path.join(HERE, "transition_writer.py"), ticks, out + ".part",
                        "--chunk", str(self.args.chunk), "--demo-id", did])
            os.replace(out + ".part", out)
            m = re.search(r": (\d+) transitions", wout)
            row["transitions"] = m.group(1) if m else ""
            m = re.search(r"rounds: (\d+) live windows", wout)
            row["rounds"] = m.group(1) if m else ""
            row["status"] = "ok"
            self.ok += 1
            self.done.add(did)
            self.done_src[did] = same_download(src)
        except Exception as ex:
            row["note"] = str(ex)
            self.fail += 1
        finally:
            for f in (dem if entry is not None else None, ticks,
                      os.path.splitext(ticks)[0] + ".events.parquet", out + ".part"):
                if f and os.path.exists(f):
                    os.remove(f)
        row["seconds"] = "%.0f" % (time.time() - t0)
        self.w.writerow(row)
        self.mf.flush()
        print("%-6s %-55s %-12s rounds=%-3s transitions=%-7s %4ss %s" % (
            row["status"], did[:55], row["map"], row["rounds"], row["transitions"],
            row["seconds"], row["note"]), flush=True)

    def close(self):
        self.mf.close()
        shutil.rmtree(self.scratch, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+", help=".dem files, folders, or archives")
    ap.add_argument("--out", default=os.path.join(HERE, "data", "demos"))
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--min-free-gb", type=float, default=2.0)
    ap.add_argument("--force", action="store_true", help="reprocess demos already done")
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help="stop starting new demos after this many seconds (0 = no limit)")
    args = ap.parse_args()
    b = Batch(args)
    stopped = False
    try:
        for src in expand(args.sources):
            if stopped:
                break
            low = src.lower()
            if low.endswith(".dem"):
                did = demo_id(src)
                if b.is_done(did):
                    b.skip += 1
                    continue
                if b.out_of_time():
                    stopped = True
                    break
                b.one(did, src, "")
            elif low.endswith(ARCHIVES):
                import libarchive
                try:
                    with libarchive.file_reader(src) as a:
                        for e in a:
                            if not (e.isfile and e.pathname.lower().endswith(".dem")):
                                continue
                            did = demo_id(e.pathname)
                            if b.is_done(did):
                                prev = b.done_src.get(did)
                                if prev and prev != same_download(src):
                                    b.fail += 1
                                    print("COLLISION %s: already done from %s, now in %s -- not overwritten"
                                          % (did, prev, os.path.basename(src)), flush=True)
                                    b.w.writerow({"id": did, "source": os.path.basename(src), "member": e.pathname,
                                                  "status": "collision", "note": "id already done from " + prev})
                                    b.mf.flush()
                                else:
                                    b.skip += 1
                                continue
                            if b.out_of_time():
                                stopped = True
                                break
                            b.one(did, src, e.pathname, e)
                except Exception as ex:
                    b.fail += 1
                    print("failed archive %s: %s" % (os.path.basename(src), ex), flush=True)
    finally:
        b.close()
    print("%s: %d ok, %d failed, %d already done -> %s" % (
        "STOPPED at time budget (rerun to continue)" if stopped else "done",
        b.ok, b.fail, b.skip, args.out), flush=True)


if __name__ == "__main__":
    main()
