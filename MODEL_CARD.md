# PlayWM-R2 (from-scratch reproduction)

A from-scratch retrain of PlayWM, a small latent world model with a
steps-to-goal critic and a planner, for the Push-T task. Trained and
graded by Qrius as a reproduction. These are not the original weights.

## Result

Graded on the sealed Push-T Pro test split (jepa_dojo, task_set
3ccbb0b6d3c8), on these weights:

| Run | Weights | Solved | 95% CI |
| --- | --- | --- | --- |
| This model (R2) | retrained from scratch | 486/500 (0.972) | 0.954-0.983 |
| PlayWM (R1) | original released weights, our hardware | 474/500 (0.948) | 0.925-0.964 |
| PlayWM (published) | original | 478/500 (0.956) | - |

The published 478/500 is inside this model's 95% interval, so this run
matches the original. The +8 over published is within the confidence
interval: this reproduces PlayWM, it does not beat it.

By difficulty (R2): move <100px 1.000, 100-200px 0.966, >=200px 0.967,
turn <60deg 0.967, 60-120deg 0.976, >=120deg 0.973, goal near wall 0.961.
Median 59 steps; 0 non-finite actions; no privileged inputs.

## Training

- From random init, one NVIDIA A40 (48 GB), ~13.5 h, ~$8.
- Recipe and code: PlayWM, commit 21da4a82158c5943eff15619a9462bdc5ddfa55f.
- Play data: 2,000 reward-free episodes; generated-data digest matched the reference.
- Files: encoder.pt, world.pt, critic.pt, proposer.pt, value_phi.pt.

## Rerun

    git clone https://github.com/halcdev/playwm && cd playwm && pip install -e .
    # place the .pt files in runs/playwm/
    python -m jepa_dojo.pusht_pro.grade --policy playwm.policy --split test \
      --policy-arg '{"weights_dir": "runs/playwm"}'

Scores vary by GPU and seed.

## License and attribution

PlayWM is MIT licensed, (c) 2026 Haddy Alchaer (github.com/halcdev/playwm).
These retrained weights are redistributed under the same MIT license, with
attribution. The Push-T Pro benchmark is from jepa_dojo (halcdev).

Retrained by Qrius.
