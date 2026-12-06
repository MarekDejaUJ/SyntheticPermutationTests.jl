# Changelog

## 0.3.1

- `spce_test` and `spce` return `n_failed_holdout`, the number of holdout fits that missed the
  accuracy certificate; `certified` keeps its meaning (the weights the comparisons use).
- README: choosing the windows (`T_pre`, `leads`) and comparing candidate windows with `spce_power`.
- Docstring of `SPCEConfig`: `demean = false` gives the fit of version 0.1.

## 0.3.0

- The weights of the differenced comparison are fitted on outcomes centred by each unit's mean over
  the fitting periods (`demean = true`), and its penalty is chosen by the holdout on centred
  outcomes; `demean = false` restores the fit of 0.1.0.
- Early-baseline comparison (`early`): the weights of the differenced comparison with each unit's
  mean over the fitting periods as baseline; rules `combined_early` and `calibrated_early`, and the
  pre-intervention check `check_early`.
- Block randomization: `blocks` restricts relabelling to permutations within blocks.
- Cluster randomization: `clusters` analyses cluster means and relabels whole clusters.
- All comparisons use the same reference label vectors (`common_labels = true`), which changes
  the reference draws for a given seed relative to 0.1.0; `common_labels = false` restores them.
- Calibrated combined rule (`calibrated`, cap `cfg.cap = 0.10`) and `calibrated_combined`.
- `spce_power`: detectable effects of a planned analysis from pre-intervention outcomes.
- Result fields `matched`, `differenced`, `check_matched`, `check_differenced` (the 0.1.0 names
  `M`, `D`, `fals_M`, `fals_D` remain).
- `SPCEScores` holds the residuals `E` and `fE`.

## 0.1.0

- First release.
