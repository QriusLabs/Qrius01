# Qrius

A latent world model lab that plans. We build small models that plan
through a learned world model, matching large models that only react at
a fraction of the compute. We use open JEPA weights as our starting
tool; the bet is latent-space planning, not any single architecture.
First proof: Counter-Strike 2.

Every result here ships with weights, a grader and the exact command to
rerun it.

## Results

| # | Date | Result | Rerun |
| --- | --- | --- | --- |
| R1 | 2026-12-09 | Verified released PlayWM weights: 0.948 (474/500) on Push-T Pro, ~$0.10 on a 3080 Ti | RUNPOD.md |

## Reproduce R1

Needs a Linux machine with an NVIDIA GPU (>=8 GB; a 24 GB 4090 is cheap
and plenty), Python 3.10+ and PyTorch 2.1+ with CUDA. Does not run on
macOS. On the rented pod, run these directly:

    git clone https://github.com/halcdev/playwm && cd playwm
    pip install -e .
    python -m jepa_dojo.pusht_pro.grade --policy playwm.policy --split test | tee R1_result.json

PlayWM (halcdev/playwm, MIT) reports 478/500 on one A100 in 10-13 min.
Scores vary by GPU and seed; we report ours as measured. See RUNPOD.md
for the full copy-paste block. (reproduce_playwm.sh is a local
convenience; it lives here on the Mac, so copy it to the pod if you want
the wrapper, otherwise just paste the commands above.)

## License

MIT. (Default for an open research lab; change before first publish if
you want something else.)
