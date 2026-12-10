# Results

Open log of Qrius reproduction runs. Every number is graded on the sealed
Push-T Pro test split (jepa_dojo) and is rerunnable; see RUNPOD.md.

## R1 - PlayWM released weights (verification)

- 0.948 (474/500), 95% CI [0.925, 0.964]. One RTX 3080 Ti, ~$0.10.
- Graded the original released weights (policy_arg null). Matches the
  published ~478/500. This verifies the pipeline; it is not a reproduction.

## R2 - PlayWM retrained from scratch

- 0.972 (486/500), 95% CI [0.954, 0.983]. One A40, ~13.5 h, ~$8.
- Graded on our from-scratch weights (weights_dir), same test set as R1.
- Published PlayWM is 478/500 (0.956), inside our interval, so this
  matches the original. The +8 is within the CI: a reproduction, not a win.
- By difficulty: move <100px 1.000, 100-200px 0.966, >=200px 0.967;
  turn <60deg 0.967, 60-120deg 0.976, >=120deg 0.973; goal near wall 0.961.
- Weights under r2/. Recipe: PlayWM commit 21da4a82.
