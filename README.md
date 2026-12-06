# SyntheticPermutationTests.jl

SyntheticPermutationTests.jl implements SPCE (Synthetic Permutation Causal Evaluator), a randomization test for the effect of an intervention on a group of treated units observed in a panel, such as researchers whose citations are followed over years. Every unit, treated or control, receives penalized synthetic-control weights over all other units, fitted on pre-intervention outcomes without the treatment labels. The test compares the residuals of treated and control units with a studentized statistic and a plus-one p-value over random relabellings, so under random assignment of the treatment the test of no effect has exact level for any panel size and outcome distribution.

Three comparisons are computed from the same panel. The matched comparison fits the weights on all pre-intervention periods. The two differenced comparisons fit the weights on the earlier pre-intervention periods (all but the last `leads`), on outcomes centred by each unit's own mean over those periods, so the weights do not depend on a unit's level. The differenced comparison subtracts each unit's mean over the last `leads` pre-intervention periods; the early-baseline comparison subtracts each unit's mean over the fitting periods, so a transitory shock in the last pre-intervention periods enters neither its weights nor its baseline. The combined rule rejects when the matched and a differenced comparison both reject and reports the union of their confidence intervals; the combined rule keeps its level when the premise of either comparison holds.

## Installation

```julia
using Pkg
Pkg.add("SyntheticPermutationTests")
```

## Average effect on the treated

```julia
using SyntheticPermutationTests

Y = log1p.(citations)            # N × T matrix: units in rows, periods in columns
Z = treated                      # Vector{Bool} of length N

res = spce(Y, Z; cfg=SPCEConfig(T_pre=6), seed="analysis-1")

res.combined.p                   # p-value of no effect, combined rule
(res.combined.ci_lo, res.combined.ci_hi)
res.M.estimate, res.M.p          # matched comparison
res.D.estimate, res.D.p          # differenced comparison
res.early.estimate, res.early.p  # early-baseline comparison
res.combined_early.p             # combined rule, matched and early-baseline comparisons
res.calibrated.p                 # calibrated combined rule
res.fals_M.p, res.fals_D.p       # pre-intervention check
res.certified                    # every weight problem met its accuracy certificate
```

`T_pre` is the number of pre-intervention periods; the remaining periods are post-intervention unless `post` lists them. The estimate targets the average effect on the treated units over the post-intervention periods, on the scale of `Y`. With `Y = log(1 + count)` an effect `τ` multiplies one plus the count by `exp(τ)`.

The preparation reads pre-intervention outcomes only and can serve several assignments:

```julia
prep   = spce_prepare(Y; cfg=SPCEConfig(T_pre=6))
scores = spce_scores(prep, Y)
res    = spce_test(prep, scores, Z; seed="analysis-1")
```

## Block and cluster randomization

```julia
res = spce(Y, Z; cfg=SPCEConfig(T_pre=6), seed="analysis-1", blocks=block_id)
res = spce(Y, Z; cfg=SPCEConfig(T_pre=6), seed="analysis-1", clusters=cluster_id)
```

`blocks` restricts the relabelling to permutations within blocks. `clusters` analyses cluster means and relabels whole clusters; the estimate then targets the average effect over clusters.

## Planning

```julia
plan = spce_power(Ypre; n1=30)
plan.detectable[:combined]       # smallest negative and positive effects detected with power 0.8
```

`spce_power` adds effects to pseudo-treated units in a panel of pre-intervention outcomes and returns the rejection rate of every rule at every effect. By default the first half of the periods serves as fitting window and the second half as pseudo post-intervention window, so with `leads = 3` the panel needs at least ten periods.

## Choosing the windows

The exact level of the test under random assignment holds for any number of pre-intervention periods `T_pre` and any `leads` the procedure accepts: `1 <= leads <= T_pre - 2`, and `T_pre >= 4` when the pre-intervention check is on. The windows change power and the size of departures from the nominal level when assignment is selective.

- `leads` sets the periods that the early-baseline comparison leaves out and that the differenced comparison averages into its baseline. Choose it to cover the periods in which a shock that could have driven selection may have occurred. A longer `leads` shortens the fitting window of both differenced comparisons.
- More pre-intervention periods give more precise weights and baselines. Power rises, and a comparison whose premise fails rejects more often under no effect, so a combined rule matters more in long panels.
- Compare candidate windows on your own units before the intervention: give `spce_power` a panel of `T_pre + length(post)` pre-intervention periods with `cfg = SPCEConfig(T_pre = T_pre, leads = leads)`, so that the planning run has the windows of the planned analysis, and repeat for each candidate.

```julia
for (Tp, L) in [(6, 3), (8, 3), (8, 2)]
    plan = spce_power(Ypre[:, end-(Tp+4)+1:end]; n1=30, cfg=SPCEConfig(T_pre=Tp, leads=L, falsification=false))
    println((Tp, L), " ", plan.detectable[:combined])
end
```

## Effects in subgroups

```julia
groups = field_code              # Vector{Int}, labels 1:G fixed before the intervention

sub = spce_subgroups(Y, Z, groups; cfg=SPCEConfig(T_pre=6), seed="analysis-1")

sub.combined.p                   # per subgroup, combined rule
sub.combined.p_fwer              # familywise p-values over subgroups
sub.pairs, sub.combined.p_het    # tests of equal effects between subgroup pairs
sub.M.estimate, sub.D.estimate
```

The test for one subgroup relabels the units of that subgroup only and keeps the labels of all other units, so under random assignment within subgroups the test is exact whatever the effects in the other subgroups.

## Settings

| Field of `SPCEConfig` | Default | Meaning |
|---|---|---|
| `T_pre` | 6 | Pre-intervention periods, columns `1:T_pre` |
| `post` | all later columns | Post-intervention columns |
| `B` | 9999 | Random relabellings |
| `alpha` | 0.05 | Level of tests and intervals |
| `leads` | 3 | Pre-intervention periods averaged and subtracted by the differenced comparison, and left out of the fit of both differenced comparisons |
| `demean` | true | Fit the weights of the differenced comparisons on centred outcomes (false: on the outcomes, as in version 0.1) |
| `common_labels` | true | All comparisons use the same relabellings (false: separate relabellings per comparison, as in version 0.1) |
| `cap` | 0.10 | Largest p-value of either comparison at which the calibrated combined rule can reject |
| `falsification` | true | Pre-intervention check at a pseudo-onset |
| `tau_grid` | empty | Further null values whose p-values are returned in `p_tau` |
| `lambdas` | 0 and 10^-2 to 10^2 | Grid of the distance penalty, chosen by a one-period-ahead holdout |
| `kkt_tol`, `maxit` | 1e-8, 2000 | Accuracy certificate and iteration limit of each weight problem |
| `eps_rel`, `tie_tol` | 1e-6, 1e-6 | Ridge and tie tolerance |
| `q_support`, `nbins` | 1, 1 | Share of units analysed and number of relabelling strata |
| `gammas` | 1 to 3 | Grid of the sensitivity bound |

A panel in which a weight problem misses its accuracy certificate yields no test result: `certified` is false and the comparisons are reported as not evaluable.

## Assumptions

The exact level of the test of no effect requires that every set of treated units of the observed size was equally likely to be treated (within subgroups for subgroup tests), no effect before the onset and no interference between units. Confidence intervals invert tests of a constant effect. Under selective assignment the matched comparison relies on treatment depending on the observed pre-intervention trajectory, the differenced comparison on the absence of a transitory shock in the subtracted periods, and the early-baseline comparison on the absence of a transitory shock in the fitting periods; both differenced comparisons rely on the absence of differences in trends between treated units and their weighted donors.

## License

GPL-3.0-only. Copyright (C) 2026 Marek Deja.
