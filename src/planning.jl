"""
    spce_power(Y; n1, deltas, draws=200, seed="SPCE-power", cfg, labels=nothing,
               blocks=nothing, clusters=nothing, target=0.8) -> NamedTuple

Detectable effects of a planned analysis, measured on outcomes observed before any
intervention. `Y` holds pre-intervention periods only; `cfg.T_pre` splits them into a fitting
window and a pseudo post-intervention window (default: half the periods each). In each of
`draws` draws, `n1` units receive a pseudo treatment (complete randomization, or the label
vector returned by `labels(rng)`), every effect in `±deltas` is added to their pseudo
post-intervention outcomes, and the rules are applied: matched, differenced and early-baseline
comparison, and the combined and calibrated combined rules of the matched comparison with
each differenced comparison. Returns the rejection rate of every
rule at every effect and, per rule and sign, the smallest effect reaching `target`.
"""
function spce_power(Y::AbstractMatrix{<:Real}; n1::Integer,
                    deltas::AbstractVector{<:Real}=[0.05k for k in 1:20],
                    draws::Integer=200, seed::AbstractString="SPCE-power",
                    cfg::SPCEConfig=SPCEConfig(T_pre=fld(size(Y, 2), 2), B=999,
                                               falsification=false),
                    labels=nothing, blocks=nothing, clusters=nothing, target::Real=0.8)
    N, T = size(Y)
    (1 <= n1 < N) || throw(ArgumentError("n1 must lie in 1:N-1"))
    all(>(0), deltas) || throw(ArgumentError("deltas must be positive"))
    cfg = _resolve(cfg, T)
    prep = spce_prepare(Y; cfg=cfg)
    rules = (:matched, :differenced, :combined, :calibrated,
             :early, :combined_early, :calibrated_early)
    grid = vcat(-reverse(collect(Float64, deltas)), collect(Float64, deltas))
    rate = Dict(r => zeros(length(grid)) for r in rules)
    prep.n_failed == 0 || return (certified=false, grid=grid, rate=rate,
                                  detectable=Dict(r => (NaN, NaN) for r in rules))
    Yf = Float64.(Y)
    post = cfg.post
    for k in 1:draws
        s = seed * "|draw=" * lpad(string(k), 4, '0')
        rng = Xoshiro(seed64(s))
        Z = if labels === nothing
            z = falses(N); z[randperm(rng, N)[1:n1]] .= true; Vector{Bool}(z)
        else
            Vector{Bool}(labels(rng))
        end
        for (j, d) in enumerate(grid)
            Y2 = copy(Yf)
            Y2[Z, post] .+= d
            r = spce_test(prep, spce_scores(prep, Y2), Z; seed=s, blocks=blocks,
                          clusters=clusters)
            r.certified || continue
            pm = r.matched.evaluable && r.matched.p <= cfg.alpha
            pd = r.differenced.evaluable && r.differenced.p <= cfg.alpha
            pe = r.early.evaluable && r.early.p <= cfg.alpha
            rate[:matched][j] += pm
            rate[:differenced][j] += pd
            rate[:combined][j] += pm && pd
            rate[:calibrated][j] += r.calibrated.reject
            rate[:early][j] += pe
            rate[:combined_early][j] += pm && pe
            rate[:calibrated_early][j] += r.calibrated_early.reject
        end
    end
    for r in rules
        rate[r] ./= draws
    end
    function smallest(r, sgn)
        idx = sgn > 0 ? findall(>(0), grid) : reverse(findall(<(0), grid))
        i = findfirst(j -> rate[r][j] >= target, idx)
        return i === nothing ? NaN : grid[idx[i]]
    end
    detectable = Dict(r => (smallest(r, -1), smallest(r, 1)) for r in rules)
    return (certified=true, grid=grid, rate=rate, detectable=detectable)
end
