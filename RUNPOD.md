# RunPod quick start

## R1 - grade the released weights (under $1)

1. Deploy a pod with a RECENT NVIDIA driver (R580 / CUDA 13) so you skip
   the Warp wheel step. Any card >=8 GB; a 24 GB RTX 4090 Community is
   cheap. Verify the live price at booking (A6000-vs-4090 ordering has
   looked stale).

2. In the pod terminal:

    git clone https://github.com/halcdev/playwm
    cd playwm
    pip install -e .
    python -m jepa_dojo.pusht_pro.grade --policy playwm.policy --split test | tee R1_result.json
    python -I -c "import json; d=json.load(open('R1_result.json')); print('R1 OK, solved:', d.get('solved'))"

   - First run compiles Warp kernels (a few minutes, once).
   - Smaller card: add  --policy-arg '{"N": 256}'
   - Old driver only (if Warp errors):
     pip install "warp-lang @ https://github.com/NVIDIA/warp/releases/download/v1.19.0/warp_lang-1.19.0+cu12-py3-none-manylinux_2_28_x86_64.whl"

   If the check fails, logs got into the file: keep only the {...} block.

3. Copy R1_result.json back. It holds the fraction solved and a 95%
   interval. Expected ~478/500; yours varies by GPU and seed. Report it
   as measured.

## R2 - train from scratch (48 GB card, ~11 GPU-hours, ~$10-25)

    bash playwm/train/all.sh runs/playwm
    python -m jepa_dojo.pusht_pro.grade --policy playwm.policy --split test --policy-arg '{"weights_dir": "runs/playwm"}' | tee R2_raw.txt
    python -I -c "import json; t=open('R2_raw.txt').read(); d=json.loads(t[t.index('{'):t.rindex('}')+1]); print('R2 solved:', d['solved'], 'trained_on:', repr(d.get('trained_on')))"

weights_dir is a VERIFIED --policy-arg key (policy.py DEFAULTS; unknown keys
raise ValueError, so it cannot silently grade the shipped weights). A
from-scratch score lands near but not equal to 478/500; exactly 478 would mean
it loaded the shipped weights, not yours.

Only Stage 5 needs 48 GB; stages 0-4 and 6 fit on 24 GB if you split to
save cost. Won't bit-match shipped weights (expected).
