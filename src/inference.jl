using Random, Statistics, Distributions

struct PermDesign
    units::Vector{Vector{Int}}
    treated::Vector{Vector{Int}}
    n1::Vector{Int}
    target::Vector{Int}
    wt::Vector{Float64}
    ntargets::Int
    n1T::Vector{Int}
    n0T::Vector{Int}
    inU::BitVector
    support::BitVector
    threshold::Float64
    nbins::Int
end

default_nbins(n1::Integer) = clamp(fld(n1, 10), 1, 10)

function spce_design(phi::AbstractVector{<:Real}, level::AbstractVector{<:Real},
                      Z::AbstractVector{Bool}; q::Real=0.75, nbins::Integer=0,
                      groups::Union{Nothing,AbstractVector{<:Integer}}=nothing,
                      blocks::Union{Nothing,AbstractVector{<:Integer}}=nothing,
                      tol::Real=0.0)
    N = length(Z)
    (length(phi) == N && length(level) == N) || throw(DimensionMismatch("design inputs"))
    all(isfinite, phi) && all(isfinite, level) || throw(ArgumentError("non-finite φ or level"))
    0 < q <= 1 || throw(ArgumentError("q must lie in (0, 1]"))
    tol >= 0 || throw(ArgumentError("tol must be ≥ 0"))
    groups === nothing || length(groups) == N || throw(DimensionMismatch("groups"))
    blocks === nothing || length(blocks) == N || throw(DimensionMismatch("blocks"))
    thr = quantile(collect(Float64, phi), q)
    support = BitVector(phi .<= thr + tol)
    K = nbins > 0 ? Int(nbins) : default_nbins(count(Z))
    lv = Float64[level[i] for i in 1:N if support[i]]
    edges = (K > 1 && !isempty(lv)) ? [quantile(lv, k / K) for k in 1:K-1] : Float64[]
    bin = blocks === nothing ? [1 + count(e -> level[i] > e, edges) for i in 1:N] :
          Int[blocks[i] for i in 1:N]
    G = groups === nothing ? 1 : max(1, maximum(groups; init=0))
    cellunits = Dict{Tuple{Int,Int},Vector{Int}}()
    for i in 1:N
        support[i] || continue
        g = groups === nothing ? 1 : Int(groups[i])
        g >= 1 || continue
        push!(get!(cellunits, (g, bin[i]), Int[]), i)
    end
    units = Vector{Vector{Int}}(); treated = Vector{Vector{Int}}()
    n1s = Int[]; target = Int[]
    inU = falses(N)
    for key in sort!(collect(keys(cellunits)))
        u = cellunits[key]
        t = [i for i in u if Z[i]]
        (1 <= length(t) < length(u)) || continue
        push!(units, u); push!(treated, t); push!(n1s, length(t)); push!(target, key[1])
        inU[u] .= true
    end
    n1T = zeros(Int, G); n0T = zeros(Int, G)
    for s in eachindex(units)
        n1T[target[s]] += n1s[s]
        n0T[target[s]] += length(units[s]) - n1s[s]
    end
    wt = [n1s[s] / n1T[target[s]] for s in eachindex(units)]
    return PermDesign(units, treated, n1s, target, wt, G, n1T, n0T, inU, support, thr, K)
end

struct PairStats
    A::Array{Float64,3}
    C::Array{Float64,3}
    Q0::Array{Float64,3}
    Q1::Array{Float64,3}
    Q2::Array{Float64,3}
end

@inline function _armvar(n, Sr, Sc, Srr, Scc, Src)
    return ((Srr - Sr^2 / n) / (n - 1), (Src - Sr * Sc / n) / (n - 1),
            (Scc - Sc^2 / n) / (n - 1))
end

function _accumulate!(ps::PairStats, row::Int, p::Int, g::Int, wt::Float64, k::Int, m::Int,
                      Sr, Sc, Srr, Scc, Src, TR, TC, TRR, TCC, TRC)
    n0 = m - k
    Cr, Cc, Crr, Ccc, Crc = TR - Sr, TC - Sc, TRR - Srr, TCC - Scc, TRC - Src
    ps.A[row, p, g] += wt * (Sr / k - Cr / n0)
    ps.C[row, p, g] += wt * (Sc / k - Cc / n0)
    vt = k >= 2 ? _armvar(k, Sr, Sc, Srr, Scc, Src) : _armvar(m, TR, TC, TRR, TCC, TRC)
    vc = n0 >= 2 ? _armvar(n0, Cr, Cc, Crr, Ccc, Crc) : _armvar(m, TR, TC, TRR, TCC, TRC)
    w2 = wt^2
    ps.Q0[row, p, g] += w2 * (vt[1] / k + vc[1] / n0)
    ps.Q1[row, p, g] += -2.0 * w2 * (vt[2] / k + vc[2] / n0)
    ps.Q2[row, p, g] += w2 * (vt[3] / k + vc[3] / n0)
    return nothing
end

function pair_stats(design::PermDesign, R::AbstractMatrix{<:Real}, c::AbstractVector{<:Real},
                    B::Integer, rng::AbstractRNG)
    N, P = size(R)
    length(c) == N || throw(DimensionMismatch("exposure length"))
    G = design.ntargets; ns = length(design.units)
    dims = (B + 1, P, G)
    ps = PairStats(zeros(dims), zeros(dims), zeros(dims), zeros(dims), zeros(dims))
    TR = zeros(ns, P); TRR = zeros(ns, P); TRC = zeros(ns, P)
    TC = zeros(ns); TCC = zeros(ns)
    for s in 1:ns
        for i in design.units[s]
            TC[s] += c[i]; TCC[s] += c[i]^2
            for p in 1:P
                TR[s, p] += R[i, p]; TRR[s, p] += R[i, p]^2; TRC[s, p] += R[i, p] * c[i]
            end
        end
    end
    work = [copy(u) for u in design.units]
    for row in 1:B+1
        for s in 1:ns
            k = design.n1[s]; m = length(design.units[s])
            if row == 1
                chosen = design.treated[s]
            else
                u = work[s]
                @inbounds for i in 1:k
                    j = i + floor(Int, rand(rng) * (m - i + 1))
                    u[i], u[j] = u[j], u[i]
                end
                chosen = view(u, 1:k)
            end
            Sc = 0.0; Scc = 0.0
            @inbounds for i in chosen
                Sc += c[i]; Scc += c[i]^2
            end
            g = design.target[s]
            @inbounds for p in 1:P
                Sr = 0.0; Srr = 0.0; Src = 0.0
                for i in chosen
                    x = R[i, p]
                    Sr += x; Srr += x^2; Src += x * c[i]
                end
                _accumulate!(ps, row, p, g, design.wt[s], k, m, Sr, Sc, Srr, Scc, Src,
                             TR[s, p], TC[s], TRR[s, p], TCC[s], TRC[s, p])
            end
        end
    end
    return ps
end

@inline function _tstat(a, c, q0, q1, q2, τ)
    num = a - τ * c
    Q = q0 + q1 * τ + q2 * τ^2
    Q > 0 && return num / sqrt(Q)
    return num == 0 ? 0.0 : copysign(Inf, num)
end

function pair_pvalue(ps::PairStats, p::Int, g::Int, τ0::Real; student::Bool=true)
    B1 = size(ps.A, 1)
    stat(row) = student ?
        abs(_tstat(ps.A[row, p, g], ps.C[row, p, g], ps.Q0[row, p, g], ps.Q1[row, p, g],
                   ps.Q2[row, p, g], τ0)) :
        abs(ps.A[row, p, g] - τ0 * ps.C[row, p, g])
    s1 = stat(1)
    tol = 1e-12 * (1.0 + (isfinite(s1) ? s1 : 0.0))
    hits = 0
    for row in 2:B1
        stat(row) >= s1 - tol && (hits += 1)
    end
    return (1 + hits) / B1
end

function row_stats(ps::PairStats, p::Int, g::Int, τ0::Real)
    B1 = size(ps.A, 1)
    return [abs(_tstat(ps.A[row, p, g], ps.C[row, p, g], ps.Q0[row, p, g], ps.Q1[row, p, g],
                       ps.Q2[row, p, g], τ0)) for row in 1:B1]
end

function _rank_pvalues(S::AbstractVector{<:Real})
    n = length(S)
    srt = sort(S)
    out = zeros(n)
    for b in 1:n
        tol = 1e-12 * (1.0 + (isfinite(S[b]) ? S[b] : 0.0))
        out[b] = (n - searchsortedfirst(srt, S[b] - tol) + 1) / n
    end
    return out
end

"""
    calibrated_combined(S1, S2; alpha=0.05, cap=0.10)

Calibrated combined rule from the statistics of two comparisons computed on the same label
vectors (row 1 observed, rows 2 to B + 1 reference). Each row's p-value of each comparison is
its rank among all rows; `m` is the larger of the two p-values of a row; the calibrated
p-value is the share of rows with `m` at most the observed `m`. The rule rejects when the
calibrated p-value is at most `alpha` and the observed `m` is at most `cap`.
"""
function calibrated_combined(S1::AbstractVector{<:Real}, S2::AbstractVector{<:Real};
                             alpha::Real=0.05, cap::Real=0.10)
    length(S1) == length(S2) || throw(DimensionMismatch("statistics"))
    p1 = _rank_pvalues(S1); p2 = _rank_pvalues(S2)
    m = max.(p1, p2)
    n = length(m)
    tol = 1e-12
    pcal = count(x -> x <= m[1] + tol, m) / n
    chat = sort(m)[max(1, floor(Int, alpha * n))]
    return (p=pcal, m_obs=m[1], cap=Float64(cap), c_hat=chat,
            reject=pcal <= alpha && m[1] <= cap)
end

function perm_pvalue(ref::AbstractVector{<:Real}, obs::Real)
    tol = 1e-12 * (1.0 + abs(obs))
    return (1 + count(x -> abs(x) >= abs(obs) - tol, ref)) / (length(ref) + 1)
end

const Interval = Tuple{Float64,Float64}

function _merge_intervals(iv::Vector{Interval})
    isempty(iv) && return Interval[]
    srt = sort(iv; by=first)
    out = Interval[srt[1]]
    for (lo, hi) in Iterators.drop(srt, 1)
        plo, phi = out[end]
        if lo <= phi
            out[end] = (plo, max(hi, phi))
        else
            push!(out, (lo, hi))
        end
    end
    return out
end

function _accept_set(a::Float64, c::Float64, a0::Float64, c0::Float64)
    ta = 1e-12 * (1.0 + abs(a0)); tc = 1e-12 * (1.0 + abs(c0))
    par = abs(c - c0) <= tc; anti = abs(c + c0) <= tc
    ((par && abs(a - a0) <= ta) || (anti && abs(a + a0) <= ta)) && return Interval[(-Inf, Inf)]
    f(t) = (s0 = abs(a0 - t * c0); abs(a - t * c) >= s0 - 1e-12 * (1.0 + s0))
    roots = Float64[]
    par || push!(roots, (a - a0) / (c - c0))
    anti || push!(roots, (a + a0) / (c + c0))
    filter!(isfinite, roots)
    sort!(unique!(roots))
    bounds = [-Inf; roots; Inf]
    out = Interval[]
    for i in 1:length(bounds)-1
        lo, hi = bounds[i], bounds[i+1]
        t = lo == -Inf ? (hi == Inf ? 0.0 : hi - 1.0 - abs(hi)) :
            hi == Inf ? lo + 1.0 + abs(lo) : (lo + hi) / 2
        f(t) && push!(out, (lo, hi))
    end
    for t in roots
        push!(out, (t, t))
    end
    return _merge_intervals(out)
end

function invert_affine_test(A::AbstractVector{<:Real}, C::AbstractVector{<:Real},
                            a0::Real, c0::Real; alpha::Real=0.05)
    0 < alpha < 1 || throw(ArgumentError("alpha"))
    B = length(A)
    length(C) == B || throw(DimensionMismatch("A and C"))
    needed = floor(Int, alpha * (B + 1))
    needed == 0 && return (intervals=Interval[(-Inf, Inf)], lo=-Inf, hi=Inf, bounded=false,
                           components=1)
    events = Dict{Float64,Tuple{Int,Int}}()
    active = 0
    for b in 1:B
        for (lo, hi) in _accept_set(Float64(A[b]), Float64(C[b]), Float64(a0), Float64(c0))
            if lo == -Inf
                active += 1
            else
                s, e = get(events, lo, (0, 0)); events[lo] = (s + 1, e)
            end
            if hi != Inf
                s, e = get(events, hi, (0, 0)); events[hi] = (s, e + 1)
            end
        end
    end
    iv = Interval[]
    left = -Inf
    for x in sort!(collect(keys(events)))
        active >= needed && push!(iv, (left, x))
        starts, ends = events[x]
        active + starts >= needed && push!(iv, (x, x))
        active += starts - ends
        left = x
    end
    active >= needed && push!(iv, (left, Inf))
    res = _merge_intervals(iv)
    isempty(res) && return (intervals=Interval[], lo=NaN, hi=NaN, bounded=true, components=0)
    return (intervals=res, lo=res[1][1], hi=res[end][2],
            bounded=isfinite(res[1][1]) && isfinite(res[end][2]), components=length(res))
end

function invert_student(ps::PairStats, p::Int, g::Int; alpha::Real=0.05, rel::Real=1e-9)
    a = ps.A[1, p, g]; c = ps.C[1, p, g]
    (c != 0 && isfinite(a / c)) || return (lo=NaN, hi=NaN, bounded=false, estimate=NaN)
    est = a / c
    Q = ps.Q0[1, p, g] + ps.Q1[1, p, g] * est + ps.Q2[1, p, g] * est^2
    scale = Q > 0 ? sqrt(Q) / abs(c) : max(abs(est), 1.0) * 1e-3
    pv(t) = pair_pvalue(ps, p, g, t; student=true)
    function edge(dir)
        inside = est
        step = scale
        outside = NaN
        for _ in 1:60
            t = est + dir * step
            if pv(t) <= alpha
                outside = t; break
            end
            inside = t
            step *= 2
        end
        isnan(outside) && return dir * Inf
        for _ in 1:200
            abs(outside - inside) <= rel * scale && break
            mid = (inside + outside) / 2
            pv(mid) <= alpha ? (outside = mid) : (inside = mid)
        end
        return inside
    end
    lo = edge(-1.0); hi = edge(1.0)
    return (lo=lo, hi=hi, bounded=isfinite(lo) && isfinite(hi), estimate=est)
end

function maxT_student(ps::PairStats, cols::AbstractVector{<:Integer}, g::Int; τ0::Real=0.0)
    B1 = size(ps.A, 1)
    T(row, p) = abs(_tstat(ps.A[row, p, g], ps.C[row, p, g], ps.Q0[row, p, g],
                           ps.Q1[row, p, g], ps.Q2[row, p, g], τ0))
    zobs = [T(1, p) for p in cols]
    Mb = [maximum(T(row, p) for p in cols) for row in 2:B1]
    tol = 1e-12
    pglob = (1 + count(x -> x >= maximum(zobs) - tol, Mb)) / B1
    padj = [(1 + count(x -> x >= z - tol, Mb)) / B1 for z in zobs]
    return pglob, padj
end

function contrast_pvalue(ps::PairStats, p::Int, g::Int, h::Int)
    B1 = size(ps.A, 1)
    T(row) = begin
        num = ps.A[row, p, g] - ps.A[row, p, h]
        Q = ps.Q0[row, p, g] + ps.Q0[row, p, h]
        Q > 0 ? abs(num) / sqrt(Q) : (num == 0 ? 0.0 : Inf)
    end
    t1 = T(1)
    tol = 1e-12 * (1.0 + (isfinite(t1) ? t1 : 0.0))
    return (1 + count(row -> T(row) >= t1 - tol, 2:B1)) / B1
end

function _stratum_moments(cs1::Vector{Float64}, cs2::Vector{Float64}, n1::Int, k::Int,
                          Γ::Float64)
    m = length(cs1)
    lo = max(0, n1 - (m - k)); hi = min(k, n1)
    m1 = k > 0 ? cs1[k] / k : 0.0
    v1 = k > 0 ? max(cs2[k] / k - m1^2, 0.0) : 0.0
    nk = m - k
    s1k = k > 0 ? cs1[k] : 0.0; s2k = k > 0 ? cs2[k] : 0.0
    m0 = nk > 0 ? (cs1[m] - s1k) / nk : 0.0
    v0 = nk > 0 ? max((cs2[m] - s2k) / nk - m0^2, 0.0) : 0.0
    lw = zeros(hi - lo + 1)
    for x in lo:hi-1
        lw[x-lo+2] = lw[x-lo+1] + log((k - x) * (n1 - x)) -
                     log((x + 1) * (m - k - n1 + x + 1)) + log(Γ)
    end
    lw .-= maximum(lw)
    pr = exp.(lw); pr ./= sum(pr)
    E = 0.0; E2 = 0.0
    for (q, x) in enumerate(lo:hi)
        cm = x * m1 + (n1 - x) * m0
        cv = (k > 1 ? x * (k - x) / (k - 1) * v1 : 0.0) +
             (nk > 1 ? (n1 - x) * (nk - (n1 - x)) / (nk - 1) * v0 : 0.0)
        E += pr[q] * cm
        E2 += pr[q] * (cv + cm^2)
    end
    return E, max(E2 - E^2, 0.0)
end

function sensitivity_pvalues(design::PermDesign, r::AbstractVector{<:Real}, obs::Real,
                             gammas::AbstractVector{<:Real}; target::Integer=1)
    sgn = obs >= 0 ? 1.0 : -1.0
    out = zeros(length(gammas))
    strata = [s for s in eachindex(design.units) if design.target[s] == target]
    for (gi, Γ) in enumerate(gammas)
        Γ >= 1 || throw(ArgumentError("Γ must be ≥ 1"))
        mu = 0.0; V = 0.0
        for s in strata
            x = sort(sgn .* Float64[r[i] for i in design.units[s]]; rev=true)
            cs1 = cumsum(x); cs2 = cumsum(x .^ 2)
            m = length(x); k1 = design.n1[s]; n0 = m - k1
            c1 = design.wt[s] * (1.0 / k1 + 1.0 / n0); c0 = design.wt[s] / n0
            bestE = -Inf; bestV = 0.0
            for k in 0:m
                E, Vk = _stratum_moments(cs1, cs2, k1, k, Float64(Γ))
                tolE = 1e-12 * (1 + abs(E))
                if E > bestE + tolE || (abs(E - bestE) <= tolE && Vk > bestV)
                    bestE = E; bestV = Vk
                end
            end
            mu += c1 * bestE - c0 * cs1[m]
            V += c1^2 * bestV
        end
        z = V > 0 ? (sgn * obs - mu) / sqrt(V) : (sgn * obs > mu ? Inf : -Inf)
        out[gi] = min(1.0, 2.0 * ccdf(Normal(), z))
    end
    return out
end

function gamma_star(gammas, pvals; alpha=0.05)
    ok = [Γ for (Γ, p) in zip(gammas, pvals) if p <= alpha]
    return isempty(ok) ? NaN : maximum(ok)
end
