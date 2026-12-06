using Random, Statistics

"""
    SPCEConfig(; T_pre=6, post=Int[], B=9999, alpha=0.05, leads=3, demean=true,
               falsification=true, tau_grid=Float64[], kwargs...)

Settings of the procedure. `T_pre` is the number of pre-intervention periods (columns
`1:T_pre` of the outcome matrix); `post` lists the post-intervention columns (empty: all
columns after `T_pre`). The matched comparison fits the weights on periods `1:T_pre`. The
differenced comparisons fit their weights on `1:T_pre-leads`, on outcomes centred by each
unit's mean over those periods when `demean` is true (false: on the outcomes themselves, as
in version 0.1); the differenced comparison subtracts each unit's mean over the last `leads`
pre-intervention periods, and the early-baseline comparison subtracts each unit's mean over
the fitting periods `1:T_pre-leads`. `B` is the number of random relabellings, `alpha` the
level of tests and intervals, `falsification` adds the pre-intervention check, and
`tau_grid` lists further null values whose p-values are returned (`p_tau`).

Numerical settings: `lambdas` (grid of the distance penalty), `eps_rel` (ridge relative to
the mean squared deviation of the pre-intervention vectors), `kkt_tol` (accuracy certificate
of each weight problem), `maxit` (iteration limit of the solver), `tie_tol`. Defaults
`q_support = 1` (all units analysed) and `nbins = 1` (one relabelling stratum) are the
settings evaluated in the accompanying simulation study; `gammas` sets the grid of the
sensitivity bound.
"""
Base.@kwdef struct SPCEConfig
    T_pre::Int = 6
    post::Vector{Int} = Int[]
    lambdas::Vector{Float64} = copy(DEFAULT_LAMBDAS)
    eps_rel::Float64 = 1e-6
    kkt_tol::Float64 = 1e-8
    maxit::Int = 2000
    q_support::Float64 = 1.0
    tie_tol::Float64 = 1e-6
    nbins::Int = 1
    B::Int = 9999
    alpha::Float64 = 0.05
    falsification::Bool = true
    gammas::Vector{Float64} = [1.0, 1.1, 1.25, 1.5, 2.0, 3.0]
    leads::Int = 3
    demean::Bool = true
    tau_grid::Vector{Float64} = Float64[]
    cap::Float64 = 0.10
    common_labels::Bool = true
end

function _check_config(cfg::SPCEConfig, T::Int)
    minpre = cfg.falsification ? 4 : 3
    cfg.T_pre >= minpre || throw(ArgumentError("T_pre must be ≥ $minpre"))
    isempty(cfg.post) && throw(ArgumentError("no post-treatment period"))
    (issorted(cfg.post) && allunique(cfg.post)) || throw(ArgumentError("post periods"))
    (cfg.post[1] > cfg.T_pre && cfg.post[end] <= T) || throw(ArgumentError("post periods out of range"))
    isempty(cfg.lambdas) && throw(ArgumentError("empty λ grid"))
    all(>=(0), cfg.lambdas) || throw(ArgumentError("λ must be ≥ 0"))
    (cfg.eps_rel > 0 && cfg.kkt_tol > 0 && cfg.B >= 19) || throw(ArgumentError("eps/tol/B"))
    (0 < cfg.q_support <= 1 && 0 < cfg.alpha < 1) || throw(ArgumentError("q_support/alpha"))
    cfg.tie_tol >= 0 || throw(ArgumentError("tie_tol must be ≥ 0"))
    (1 <= cfg.leads <= cfg.T_pre - 2) || throw(ArgumentError("leads must be in 1:T_pre-2"))
    all(isfinite, cfg.tau_grid) || throw(ArgumentError("non-finite value in tau_grid"))
    cfg.alpha <= cfg.cap < 1 || throw(ArgumentError("cap must lie in [alpha, 1)"))
    return nothing
end

function _resolve(cfg::SPCEConfig, T::Int)
    isempty(cfg.post) || return cfg
    kw = Dict{Symbol,Any}(k => getfield(cfg, k) for k in fieldnames(SPCEConfig))
    kw[:post] = collect(cfg.T_pre+1:T)
    return SPCEConfig(; kw...)
end

_phi_tol(fit::LOOFit, cfg::SPCEConfig) = cfg.tie_tol * fit.eps / cfg.eps_rel

struct SPCEPrep
    cfg::SPCEConfig
    N::Int
    T::Int
    lambda_M::Float64
    lambda_D::Float64
    cv_M::Vector{Float64}
    cv_D::Vector{Float64}
    fit_M::LOOFit
    fit_D::LOOFit
    fit_fM::Union{Nothing,LOOFit}
    fit_fD::Union{Nothing,LOOFit}
    level::Vector{Float64}
    n_failed::Int
    n_failed_cv::Int
    max_kkt::Float64
    seconds::Float64
end

function _pick_lambda(errs::AbstractVector{<:Real}, lambdas::AbstractVector{<:Real}, tie::Real)
    cut = minimum(errs) * (1 + tie)
    best = 0
    for l in eachindex(errs)
        errs[l] <= cut || continue
        (best == 0 || lambdas[l] > lambdas[best]) && (best = l)
    end
    return best
end

function _cv_select(path::Vector{LOOFit}, Y::AbstractMatrix, col::Int, tie::Real)
    yv = Float64.(Y[:, col])
    errs = [sum(abs2, yv .- loo_predict(f, yv)) for f in path]
    return _pick_lambda(errs, [f.lambda for f in path], tie), errs
end

_centre(Y::AbstractMatrix, cols) = (X = Float64.(Y); X .- mean(X[:, collect(cols)]; dims=2))

_nfail(f::LOOFit) = count(!, f.ok)
_nfail(::Nothing) = 0
_maxkkt(f::LOOFit) = maximum(f.kkt)
_maxkkt(::Nothing) = 0.0

"""
    spce_prepare(Y; cfg=SPCEConfig()) -> SPCEPrep

Label-free preparation of an outcome panel `Y` (units in rows, periods in columns): the
leave-one-out synthetic weights of every unit over all other units for the matched and the
differenced comparisons, the penalty weights chosen by a one-period-ahead holdout inside the
pre-intervention period, and the accuracy certificates. Only pre-intervention periods are
read, so one preparation serves every treatment assignment. With `cfg.demean` the weights of
the differenced comparisons, and their holdout, use outcomes centred by each unit's mean over
the fitting periods, so a unit's weights do not depend on its level.
"""
function spce_prepare(Y::AbstractMatrix{<:Real}; cfg::SPCEConfig=SPCEConfig())
    t0 = time()
    N, T = size(Y)
    cfg = _resolve(cfg, T)
    _check_config(cfg, T)
    all(isfinite, Y) || throw(ArgumentError("non-finite outcome"))
    Tp = cfg.T_pre
    kw = (eps_rel=cfg.eps_rel, tol=cfg.kkt_tol, maxit=cfg.maxit)
    pathA = loo_path(Y, 1:Tp-1, cfg.lambdas; kw...)
    pathB = loo_path(Y, 1:Tp-2, cfg.lambdas; kw...)
    iM, cvM = _cv_select(pathA, Y, Tp, cfg.tie_tol)
    k = cfg.leads
    if cfg.demean
        YB = _centre(Y, 1:Tp-2)
        pathD = loo_path(YB, 1:Tp-2, cfg.lambdas; kw...)
        iD, cvD = _cv_select(pathD, YB, Tp - 1, cfg.tie_tol)
        λD = cfg.lambdas[iD]
        fitD = k == 2 ? pathD[iD] : loo_path(_centre(Y, 1:Tp-k), 1:Tp-k, [λD]; kw...)[1]
        fitfD = !cfg.falsification ? nothing :
                k == 3 ? fitD : loo_path(_centre(Y, 1:Tp-3), 1:Tp-3, [λD]; kw...)[1]
    else
        pathD = pathB
        iD, cvD = _cv_select(pathB, Y, Tp - 1, cfg.tie_tol)
        λD = cfg.lambdas[iD]
        fitD = k == 1 ? pathA[iD] : k == 2 ? pathB[iD] : loo_path(Y, 1:Tp-k, [λD]; kw...)[1]
        fitfD = cfg.falsification ? (k == 3 ? fitD : loo_path(Y, 1:Tp-3, [λD]; kw...)[1]) : nothing
    end
    λM = cfg.lambdas[iM]
    fitM = loo_path(Y, 1:Tp, [λM]; kw...)[1]
    fitfM = cfg.falsification ? pathB[iM] : nothing
    level = vec(mean(Float64.(Y[:, 1:Tp]); dims=2))
    used = (fitM, fitD, fitfM, fitfD)
    nfail = sum(_nfail, used)
    paths = cfg.demean ? (pathA, pathB, pathD) : (pathA, pathB)
    nfail_cv = sum(p -> sum(_nfail, p), paths)
    mk = max(maximum(_maxkkt, used), maximum(p -> maximum(_maxkkt, p), paths))
    return SPCEPrep(cfg, N, T, λM, λD, cvM, cvD, fitM, fitD, fitfM, fitfD, level,
                     nfail, nfail_cv, mk, time() - t0)
end

struct SPCEScores
    M::Matrix{Float64}
    D::Matrix{Float64}
    E::Matrix{Float64}
    fM::Vector{Float64}
    fD::Vector{Float64}
    fE::Vector{Float64}
end

"""
    spce_scores(prep, Y) -> SPCEScores

Residuals of the outcomes `Y` against the synthetic weights of `prep`, for the matched, the
differenced and the early-baseline comparison (post-intervention mean and each
post-intervention period) and for the pre-intervention check.
"""
function spce_scores(prep::SPCEPrep, Y::AbstractMatrix{<:Real})
    size(Y) == (prep.N, prep.T) || throw(DimensionMismatch("panel size"))
    all(isfinite, Y) || throw(ArgumentError("non-finite outcome"))
    cfg = prep.cfg; Tp = cfg.T_pre; post = cfg.post; T1 = length(post)
    Yf = Float64.(Y)
    resid(f, v) = v .- loo_predict(f, v)
    M = zeros(prep.N, 1 + T1); D = zeros(prep.N, 1 + T1); E = zeros(prep.N, 1 + T1)
    lead = vec(mean(Yf[:, Tp-cfg.leads+1:Tp]; dims=2))
    early = vec(mean(Yf[:, 1:Tp-cfg.leads]; dims=2))
    for (q, t) in enumerate(post)
        M[:, 1+q] = resid(prep.fit_M, Yf[:, t])
        D[:, 1+q] = resid(prep.fit_D, Yf[:, t] .- lead)
        E[:, 1+q] = resid(prep.fit_D, Yf[:, t] .- early)
    end
    for X in (M, D, E)
        X[:, 1] = vec(mean(X[:, 2:end]; dims=2))
    end
    if cfg.falsification
        pseudo = vec(mean(Yf[:, Tp-1:Tp]; dims=2))
        fM = resid(prep.fit_fM, pseudo)
        fD = resid(prep.fit_fD, pseudo .- Yf[:, Tp-2])
        fE = resid(prep.fit_fD, pseudo .- vec(mean(Yf[:, 1:Tp-3]; dims=2)))
    else
        fM = fill(NaN, prep.N); fD = fill(NaN, prep.N); fE = fill(NaN, prep.N)
    end
    return SPCEScores(M, D, E, fM, fD, fE)
end

_rng(seed::AbstractString, tag::AbstractString) = Xoshiro(seed64(seed * "|an=" * tag))

_void_route(fit::LOOFit, R, Z, cfg::SPCEConfig, name::String, failure::String) =
    (comparison=name, evaluable=false, failure=failure, n1U=0, n0U=0,
     estimate=NaN, p=NaN, p_plain=NaN, ci_lo=NaN, ci_hi=NaN, ci_bounded=false,
     ci_plain_lo=NaN, ci_plain_hi=NaN, ci_plain_bounded=false,
     p_years=fill(NaN, size(R, 2) - 1), p_years_adj=fill(NaN, size(R, 2) - 1),
     p_global=NaN, p_gamma=fill(NaN, length(cfg.gammas)), gamma_star=NaN,
     p_tau=fill(NaN, length(cfg.tau_grid)), p_tau_plain=fill(NaN, length(cfg.tau_grid)),
     C0=NaN, lambda=fit.lambda, inU=falses(length(Z)), nstrata=0,
     stats=Float64[], design_units=Vector{Int}[])

function _cluster_index(clusters::AbstractVector)
    keys = sort(unique(clusters))
    pos = Dict(k => i for (i, k) in enumerate(keys))
    return [pos[x] for x in clusters], length(keys)
end

function _aggregate(clusters, R, c, Z, phi, level, blocks)
    idx, G = _cluster_index(clusters)
    n = zeros(Int, G)
    for i in eachindex(idx)
        n[idx[i]] += 1
    end
    agg(v) = (out = zeros(G); for i in eachindex(idx); out[idx[i]] += v[i]; end; out ./ n)
    Ra = zeros(G, size(R, 2))
    for p in 1:size(R, 2)
        Ra[:, p] = agg(view(R, :, p))
    end
    Zc = falses(G); Bc = zeros(Int, G); seen = falses(G)
    for i in eachindex(idx)
        g = idx[i]
        if !seen[g]
            Zc[g] = Z[i]; Bc[g] = blocks === nothing ? 1 : blocks[i]; seen[g] = true
        else
            Zc[g] == Z[i] || throw(ArgumentError("treatment varies within a cluster"))
            blocks === nothing || Bc[g] == blocks[i] ||
                throw(ArgumentError("block varies within a cluster"))
        end
    end
    return Ra, agg(c), Vector{Bool}(Zc), agg(phi), agg(level), blocks === nothing ? nothing : Bc
end

function _route(fit::LOOFit, R::Matrix{Float64}, level, Z, cfg::SPCEConfig,
                rng::AbstractRNG, name::String; blocks=nothing, clusters=nothing)
    c = Float64.(Z) .- loo_predict(fit, Float64.(Z))
    phi = loo_phi(fit)
    if clusters !== nothing
        R, c, Z, phi, level, blocks = _aggregate(clusters, R, c, Z, phi, level, blocks)
    end
    design = spce_design(phi, level, Z; q=cfg.q_support, nbins=cfg.nbins, blocks=blocks,
                          tol=_phi_tol(fit, cfg))
    n1U = design.n1T[1]; n0U = design.n0T[1]
    isempty(design.units) && return _void_route(fit, R, Z, cfg, name, "screen_empty")
    ps = pair_stats(design, R, c, cfg.B, rng)
    a0 = ps.A[1, 1, 1]; c0 = ps.C[1, 1, 1]
    est = c0 != 0 ? a0 / c0 : NaN
    p = pair_pvalue(ps, 1, 1, 0.0; student=true)
    pp = pair_pvalue(ps, 1, 1, 0.0; student=false)
    cis = invert_student(ps, 1, 1; alpha=cfg.alpha)
    cip = invert_affine_test(view(ps.A, 2:cfg.B+1, 1, 1), view(ps.C, 2:cfg.B+1, 1, 1),
                             a0, c0; alpha=cfg.alpha)
    ptau = [pair_pvalue(ps, 1, 1, t; student=true) for t in cfg.tau_grid]
    ptaup = [pair_pvalue(ps, 1, 1, t; student=false) for t in cfg.tau_grid]
    P = size(R, 2)
    py = [pair_pvalue(ps, q, 1, 0.0; student=true) for q in 2:P]
    pg, padj = maxT_student(ps, 2:P, 1)
    pgam = sensitivity_pvalues(design, view(R, :, 1), a0, cfg.gammas)
    return (comparison=name, evaluable=true, failure="", n1U=n1U, n0U=n0U, estimate=est,
            p=p, p_plain=pp, ci_lo=cis.lo, ci_hi=cis.hi, ci_bounded=cis.bounded,
            ci_plain_lo=cip.lo, ci_plain_hi=cip.hi, ci_plain_bounded=cip.bounded,
            p_years=py, p_years_adj=padj, p_global=pg, p_gamma=pgam,
            gamma_star=gamma_star(cfg.gammas, pgam; alpha=cfg.alpha),
            p_tau=ptau, p_tau_plain=ptaup, C0=c0,
            lambda=fit.lambda, inU=design.inU, nstrata=length(design.units),
            stats=row_stats(ps, 1, 1, 0.0), design_units=design.units)
end

function _falsification(fit::LOOFit, r::Vector{Float64}, level, Z, cfg, rng;
                       blocks=nothing, clusters=nothing)
    phi = loo_phi(fit)
    c = zeros(length(r))
    R = reshape(r, :, 1)
    if clusters !== nothing
        R, c, Z, phi, level, blocks = _aggregate(clusters, R, c, Z, phi, level, blocks)
        r = vec(R)
    end
    design = spce_design(phi, level, Z; q=cfg.q_support, nbins=cfg.nbins, blocks=blocks,
                          tol=_phi_tol(fit, cfg))
    isempty(design.units) && return (p=NaN, p_plain=NaN)
    ps = pair_stats(design, reshape(r, :, 1), c, cfg.B, rng)
    return (p=pair_pvalue(ps, 1, 1, 0.0; student=true),
            p_plain=pair_pvalue(ps, 1, 1, 0.0; student=false))
end

function _combine(a, b, cfg::SPCEConfig)
    both = a.evaluable && b.evaluable
    return (p=both ? max(a.p, b.p) : NaN,
            p_plain=both ? max(a.p_plain, b.p_plain) : NaN,
            ci_lo=both ? min(a.ci_lo, b.ci_lo) : NaN,
            ci_hi=both ? max(a.ci_hi, b.ci_hi) : NaN,
            ci_bounded=both && a.ci_bounded && b.ci_bounded,
            estimate_range=both ? (min(a.estimate, b.estimate), max(a.estimate, b.estimate)) : (NaN, NaN),
            gamma_star=both ? min(a.gamma_star, b.gamma_star) : NaN,
            p_tau=both ? max.(a.p_tau, b.p_tau) : fill(NaN, length(cfg.tau_grid)),
            p_tau_plain=both ? max.(a.p_tau_plain, b.p_tau_plain) : fill(NaN, length(cfg.tau_grid)))
end

function _calibrate(a, b, cfg::SPCEConfig)
    same = a.evaluable && b.evaluable && cfg.common_labels && a.design_units == b.design_units
    return same ? calibrated_combined(a.stats, b.stats; alpha=cfg.alpha, cap=cfg.cap) :
           (p=NaN, m_obs=NaN, cap=cfg.cap, c_hat=NaN, reject=false)
end

"""
    spce_test(prep, scores, Z; seed, blocks=nothing, clusters=nothing) -> NamedTuple

Randomization tests for the treatment labels `Z` (`true` for treated units). For the matched,
the differenced and the early-baseline comparison: estimate of the average effect on the treated, studentized
p-value of no effect, confidence interval by test inversion, p-values per post-intervention
period (with maxT adjustment), p-values on `cfg.tau_grid`, and a sensitivity bound.
`combined` rejects when both comparisons reject (`p` is the larger p-value) and reports the
union of the two intervals. `calibrated` holds the calibrated combined rule: with
`cfg.common_labels` all comparisons use the same reference label vectors, the larger of the
two p-values is referred to its own randomization distribution, and the rule rejects when
that calibrated p-value is at most `cfg.alpha` and the larger p-value is at most `cfg.cap`.
`combined_early` and `calibrated_early` apply the same rules to the matched and the
early-baseline comparison. `check_matched`, `check_differenced` and `check_early` hold the
pre-intervention check.

`blocks` (one integer per unit) restricts the relabelling to permutations within blocks, the
reference set of block randomization. `clusters` (one identifier per unit) analyses cluster
means of residuals and exposures and relabels whole clusters, the reference set of cluster
randomization; treatment and block must be constant within a cluster. The cluster analysis
targets the average effect over clusters, which equals the average over units only when the clusters
have equal sizes. `seed` (any string)
fixes the random relabellings. When a weight problem misses its accuracy certificate,
`certified` is false and both comparisons are returned as not evaluable with failure
`"solver_certificate"`. `certified` covers the weights the comparisons use; `n_failed_holdout`
counts holdout fits that missed the certificate, which affect only the choice of the penalty. The fields `M`, `D`, `fals_M` and `fals_D` repeat `matched`,
`differenced`, `check_matched` and `check_differenced`.
"""
function spce_test(prep::SPCEPrep, sc::SPCEScores, Z::AbstractVector{Bool};
                    seed::AbstractString, blocks=nothing, clusters=nothing)
    length(Z) == prep.N || throw(DimensionMismatch("labels"))
    n1 = count(Z)
    (1 <= n1 < prep.N) || throw(ArgumentError("need treated and control units"))
    cfg = prep.cfg
    t0 = time()
    certified = prep.n_failed == 0
    blocks === nothing || length(blocks) == prep.N || throw(DimensionMismatch("blocks"))
    clusters === nothing || length(clusters) == prep.N || throw(DimensionMismatch("clusters"))
    tagM = cfg.common_labels ? "labels" : "M"
    tagD = cfg.common_labels ? "labels" : "D"
    tagE = cfg.common_labels ? "labels" : "E"
    kw = (blocks=blocks, clusters=clusters)
    rM = certified ? _route(prep.fit_M, sc.M, prep.level, Z, cfg, _rng(seed, tagM), "matched"; kw...) :
         _void_route(prep.fit_M, sc.M, Z, cfg, "matched", "solver_certificate")
    rD = certified ? _route(prep.fit_D, sc.D, prep.level, Z, cfg, _rng(seed, tagD), "differenced"; kw...) :
         _void_route(prep.fit_D, sc.D, Z, cfg, "differenced", "solver_certificate")
    rE = certified ? _route(prep.fit_D, sc.E, prep.level, Z, cfg, _rng(seed, tagE), "early"; kw...) :
         _void_route(prep.fit_D, sc.E, Z, cfg, "early", "solver_certificate")
    if cfg.falsification && certified
        fM = _falsification(prep.fit_fM, sc.fM, prep.level, Z, cfg, _rng(seed, "fM"); kw...)
        fD = _falsification(prep.fit_fD, sc.fD, prep.level, Z, cfg, _rng(seed, "fD"); kw...)
        fE = _falsification(prep.fit_fD, sc.fE, prep.level, Z, cfg, _rng(seed, "fE"); kw...)
    else
        fM = (p=NaN, p_plain=NaN); fD = (p=NaN, p_plain=NaN); fE = (p=NaN, p_plain=NaN)
    end
    combined = _combine(rM, rD, cfg)
    combined_early = _combine(rM, rE, cfg)
    return (n1=n1, certified=certified, matched=rM, differenced=rD, early=rE,
            combined=combined, calibrated=_calibrate(rM, rD, cfg),
            combined_early=combined_early, calibrated_early=_calibrate(rM, rE, cfg),
            check_matched=fM, check_differenced=fD, check_early=fE,
            M=rM, D=rD, fals_M=fM, fals_D=fD,
            lambda_M=prep.lambda_M, lambda_D=prep.lambda_D, n_failed=prep.n_failed,
            n_failed_holdout=prep.n_failed_cv, max_kkt=prep.max_kkt, seconds_test=time() - t0)
end

"""
    spce(Y, Z; cfg=SPCEConfig(), seed="SPCE") -> NamedTuple

Prepare, score and test one panel: `spce_prepare`, `spce_scores` and `spce_test` in turn.
"""
function spce(Y::AbstractMatrix{<:Real}, Z::AbstractVector{Bool};
               cfg::SPCEConfig=SPCEConfig(), seed::AbstractString="SPCE",
               blocks=nothing, clusters=nothing)
    prep = spce_prepare(Y; cfg=cfg)
    sc = spce_scores(prep, Y)
    return merge(spce_test(prep, sc, Z; seed=seed, blocks=blocks, clusters=clusters),
                 (seconds_prepare=prep.seconds,))
end
