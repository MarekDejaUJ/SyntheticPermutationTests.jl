using Random, Statistics

"""
    spce_subgroups(Y, Z, groups; cfg=nothing, seed="SPCE", prep=nothing, gamma_het=0.001)

Effects on the treated units of subgroups fixed before the intervention, such as fields or
career stages. `groups[i]` is the subgroup label `1:G` of unit `i` (0 excludes the unit).
Weights are fitted on all units (a preparation from `spce_prepare` can be passed as `prep`;
`cfg` then sets the number of relabellings, the level and `tau_grid`, and defaults to the
settings of the preparation);
the exposure of a unit counts the treated donors of its own subgroup, and labels are
relabelled within each subgroup only, so the test for one subgroup keeps the labels of all
other units and is exact under random assignment within subgroups whatever the effects in
the other subgroups.

Returns, for the matched (`M`) and differenced (`D`) comparisons and the combined rule
(`combined`), per subgroup: numbers of treated and control units, estimate, p-value of no
effect, confidence interval, familywise p-value over subgroups (`p_fwer`), p-values on
`cfg.tau_grid`, and for every pair of subgroups (`pairs`) the p-value of equal effects
(`p_het`, maximised over a `1 - gamma_het` confidence set for the common effect, plus
`gamma_het`). When a weight problem misses its accuracy certificate, `certified` is false
and every estimate, p-value and interval is NaN.
"""
function spce_subgroups(Y::AbstractMatrix{<:Real}, Z::AbstractVector{Bool},
                        groups::AbstractVector{<:Integer}; cfg::Union{Nothing,SPCEConfig}=nothing,
                        seed::AbstractString="SPCE", prep::Union{Nothing,SPCEPrep}=nothing,
                        gamma_het::Real=0.001)
    N = size(Y, 1)
    length(Z) == N && length(groups) == N || throw(DimensionMismatch("labels"))
    gl = sort!(unique(g for g in groups if g >= 1))
    gl == collect(1:length(gl)) || throw(ArgumentError("subgroup labels must be 1:G"))
    G = length(gl)
    p = prep === nothing ? spce_prepare(Y; cfg=something(cfg, SPCEConfig())) : prep
    p.N == N || throw(DimensionMismatch("preparation"))
    cfg = cfg === nothing ? p.cfg : _resolve(cfg, p.T)
    sc = spce_scores(p, Y)
    RM = sc.M[:, 1]; RD = sc.D[:, 1]
    hM = _exposure_total(p.fit_M, Z); hD = _exposure_total(p.fit_D, Z)
    cM = _exposure_group(p.fit_M, Z, groups); cD = _exposure_group(p.fit_D, Z, groups)
    phM = loo_phi(p.fit_M); phD = loo_phi(p.fit_D); level = p.level
    tolM = _phi_tol(p.fit_M, p.cfg); tolD = _phi_tol(p.fit_D, p.cfg)
    t0 = time()
    if p.n_failed > 0
        v = _void_cate(G, cfg, groups, Z)
        return (G=G, certified=false, M=v, D=v, combined=v, pairs=v.pairs, n_failed=p.n_failed,
                max_kkt=p.max_kkt, seconds_prepare=p.seconds, seconds_test=time() - t0)
    end
    sep = hM != cM
    rM = _cate_comparison(phM, level, RM, cM, Z, groups, cfg, tolM,
                          Xoshiro(seed64(seed * "|an=cate-M")), gamma_het, sep ? hM : nothing,
                          Xoshiro(seed64(seed * "|an=cate-M-het")))
    rD = _cate_comparison(phD, level, RD, cD, Z, groups, cfg, tolD,
                          Xoshiro(seed64(seed * "|an=cate-D")), gamma_het, sep ? hD : nothing,
                          Xoshiro(seed64(seed * "|an=cate-D-het")))
    combined = (p=max.(rM.p, rD.p), p_tau=max.(rM.p_tau, rD.p_tau),
                ci_lo=min.(rM.ci_lo, rD.ci_lo), ci_hi=max.(rM.ci_hi, rD.ci_hi),
                p_fwer=max.(rM.p_fwer, rD.p_fwer), p_het=max.(rM.p_het, rD.p_het))
    return (G=G, certified=true, M=rM, D=rD, combined=combined, pairs=rM.pairs,
            n_failed=p.n_failed, max_kkt=p.max_kkt, seconds_prepare=p.seconds,
            seconds_test=time() - t0)
end

function _void_cate(G::Int, cfg::SPCEConfig, groups, Z)
    n1 = [count(i -> groups[i] == g && Z[i], eachindex(Z)) for g in 1:G]
    n0 = [count(i -> groups[i] == g && !Z[i], eachindex(Z)) for g in 1:G]
    pairs = [(g, h) for g in 1:G for h in g+1:G]
    return (n1=n1, n0=n0, estimate=fill(NaN, G), p=fill(NaN, G), p_fwer=fill(NaN, G),
            ci_lo=fill(NaN, G), ci_hi=fill(NaN, G), ci_bounded=falses(G),
            p_tau=fill(NaN, G, length(cfg.tau_grid)), pairs=pairs, p_het=fill(NaN, length(pairs)))
end

_exposure_total(fit::LOOFit, Z::AbstractVector{Bool}) = Float64.(Z) .- loo_predict(fit, Float64.(Z))

function _exposure_group(fit::LOOFit, Z::AbstractVector{Bool}, groups::AbstractVector{<:Integer})
    c = Float64.(Z)
    for g in unique(groups)
        g >= 1 || continue
        pred = loo_predict(fit, Float64.(Z .& (groups .== g)))
        for i in eachindex(c)
            groups[i] == g && (c[i] -= pred[i])
        end
    end
    return c
end

function _cate_comparison(phi, level, r, c, Z, groups, cfg::SPCEConfig, tol, rng, gamma_het,
                          chet=nothing, rnghet=rng)
    design = spce_design(phi, level, Z; q=cfg.q_support, nbins=cfg.nbins, groups=groups, tol=tol)
    G = design.ntargets
    ps = pair_stats(design, reshape(r, :, 1), c, cfg.B, rng)
    has = [design.n1T[g] > 0 && design.n0T[g] > 0 for g in 1:G]
    est = [has[g] && ps.C[1, 1, g] != 0 ? ps.A[1, 1, g] / ps.C[1, 1, g] : NaN for g in 1:G]
    p = [has[g] ? pair_pvalue(ps, 1, g, 0.0; student=true) : NaN for g in 1:G]
    ci = [has[g] ? invert_student(ps, 1, g; alpha=cfg.alpha) :
          (lo=NaN, hi=NaN, bounded=false, estimate=NaN) for g in 1:G]
    nt = length(cfg.tau_grid)
    ptau = [has[g] ? pair_pvalue(ps, 1, g, cfg.tau_grid[k]; student=true) : NaN
            for g in 1:G, k in 1:nt]
    gs = findall(has)
    pf = fill(NaN, G)
    if !isempty(gs)
        T(row, g) = abs(_tstat(ps.A[row, 1, g], ps.C[row, 1, g], ps.Q0[row, 1, g],
                               ps.Q1[row, 1, g], ps.Q2[row, 1, g], 0.0))
        Mb = [maximum(T(row, g) for g in gs) for row in 2:size(ps.A, 1)]
        for g in gs
            t1 = T(1, g)
            pf[g] = (1 + count(x -> x >= t1 - 1e-12 * (1.0 + (isfinite(t1) ? t1 : 0.0)), Mb)) / size(ps.A, 1)
        end
    end
    pairs = [(g, h) for g in 1:G for h in g+1:G]
    psh = chet === nothing ? ps : pair_stats(design, reshape(r, :, 1), chet, cfg.B, rnghet)
    phet = [has[g] && has[h] ? _het_pvalue(psh, g, h; alpha_nuisance=gamma_het) : NaN
            for (g, h) in pairs]
    return (n1=design.n1T, n0=design.n0T, estimate=est, p=p, p_fwer=pf,
            ci_lo=[x.lo for x in ci], ci_hi=[x.hi for x in ci],
            ci_bounded=[x.bounded for x in ci], p_tau=ptau, pairs=pairs, p_het=phet)
end

function _het_pvalue(ps::PairStats, g::Int, h::Int; alpha_nuisance::Real=0.001, npts::Int=41)
    cg = invert_student(ps, 1, g; alpha=alpha_nuisance)
    ch = invert_student(ps, 1, h; alpha=alpha_nuisance)
    lo = min(cg.lo, ch.lo); hi = max(cg.hi, ch.hi)
    (isfinite(lo) && isfinite(hi)) || return 1.0
    B1 = size(ps.A, 1)
    function pv(τ)
        T(row) = begin
            num = (ps.A[row, 1, g] - τ * ps.C[row, 1, g]) - (ps.A[row, 1, h] - τ * ps.C[row, 1, h])
            Q = ps.Q0[row, 1, g] + ps.Q1[row, 1, g] * τ + ps.Q2[row, 1, g] * τ^2 +
                ps.Q0[row, 1, h] + ps.Q1[row, 1, h] * τ + ps.Q2[row, 1, h] * τ^2
            Q > 0 ? abs(num) / sqrt(Q) : (num == 0 ? 0.0 : Inf)
        end
        t1 = T(1)
        tol = 1e-12 * (1.0 + (isfinite(t1) ? t1 : 0.0))
        return (1 + count(row -> T(row) >= t1 - tol, 2:B1)) / B1
    end
    pmax = maximum(pv(τ) for τ in range(lo, hi; length=npts))
    return min(1.0, pmax + alpha_nuisance)
end
