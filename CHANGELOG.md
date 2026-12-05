# Changelog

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
