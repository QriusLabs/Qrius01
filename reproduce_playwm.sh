#!/usr/bin/env bash
# Reproduce PlayWM. Source: https://github.com/halcdev/playwm (MIT)
# Usage: bash reproduce_playwm.sh [eval|train]
# Requires: Linux, NVIDIA GPU (>=8 GB for eval; 48 GB for the train
# world-model stage), Python 3.10+, PyTorch 2.1+ with CUDA. Not macOS.
# Self-bootstraps: clones playwm if missing, so it works wherever you drop it.
set -euo pipefail
MODE="${1:-eval}"

if [ ! -d playwm ]; then
  git clone https://github.com/halcdev/playwm
fi
cd playwm
pip install -e .

# Old driver only (older than R580 / CUDA 13), if Warp errors, uncomment:
# pip install "warp-lang @ https://github.com/NVIDIA/warp/releases/download/v1.19.0/warp_lang-1.19.0+cu12-py3-none-manylinux_2_28_x86_64.whl"

extract_json() {  # salvage the JSON block from a stream that has a banner above it
  python -I -c "import json,sys; t=open(sys.argv[1]).read(); s=t[t.index('{'):t.rindex('}')+1]; d=json.loads(s); open(sys.argv[2],'w').write(json.dumps(d,indent=1)); print('solved:', d['solved'], '| trained_on:', repr(d.get('trained_on')))" "$1" "$2"
}

if [ "$MODE" = "eval" ]; then
  # R1: grade the RELEASED weights. Warp's startup banner prints to STDOUT
  # (verified on a 3080 Ti run), so it lands above the JSON -- we salvage it.
  python -m jepa_dojo.pusht_pro.grade --policy playwm.policy --split test \
    > ../R1_raw.txt 2> ../R1_err.log
  extract_json ../R1_raw.txt ../R1_result.json
elif [ "$MODE" = "train" ]; then
  # R2: train from scratch. Only Stage 5 (world model) needs ~48 GB.
  bash playwm/train/all.sh runs/playwm
  # Grade YOUR trained weights. weights_dir is a VERIFIED --policy-arg key
  # (policy.py DEFAULTS; unknown keys raise ValueError, so it cannot silently
  # fall back to the shipped weights). A from-scratch score lands NEAR but not
  # equal to 478/500; exactly 478 would mean it loaded the shipped weights.
  python -m jepa_dojo.pusht_pro.grade --policy playwm.policy --split test \
    --policy-arg '{"weights_dir": "runs/playwm"}' > ../R2_raw.txt 2> ../R2_err.log
  extract_json ../R2_raw.txt ../R2_result.json
else
  echo "usage: bash reproduce_playwm.sh [eval|train]" >&2; exit 1
fi
