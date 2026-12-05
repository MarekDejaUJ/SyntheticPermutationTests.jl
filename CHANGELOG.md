# Changelog

## 0.3.0 (in development)

- The weights of the differenced comparison are fitted on outcomes centred by each unit's mean over
  the fitting periods (`demean = true`), and its penalty is chosen by the holdout on centred
  outcomes; `demean = false` restores the fit of 0.2.
- Early-baseline comparison (`early`): the weights of the differenced comparison with each unit's
  mean over the fitting periods as baseline; rules `combined_early` and `calibrated_early`, and the
  pre-intervention check `check_early`.
- `SPCEScores` holds the residuals `E` and `fE`; `spce_power` reports the early-baseline rules.

## 0.2.0 (in development)

- Block randomization: `blocks` restricts relabelling to permutations within blocks.
- Cluster randomization: `clusters` analyses cluster means and relabels whole clusters.
- Both comparisons use the same reference label vectors (`common_labels = true`), which changes
  the reference draws for a given seed relative to 0.1.0.
- Calibrated combined rule (`calibrated`, cap `cfg.cap = 0.10`) and `calibrated_combined`.
- `spce_power`: detectable effects of a planned analysis from pre-intervention outcomes.
- Result fields `matched`, `differenced`, `check_matched`, `check_differenced` (the 0.1.0 names
  `M`, `D`, `fals_M`, `fals_D` remain).

## 0.1.0

- First release.
