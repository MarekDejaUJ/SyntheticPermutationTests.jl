using LinearAlgebra, Statistics

const DEFAULT_LAMBDAS = [0.0; 10.0 .^ (-2:0.5:2)]

mutable struct PSWork
    T::Int
    m::Int
    a::Vector{Float64}
    w::Vector{Float64}
    wt::Vector{Float64}
    perm::Vector{Int}
    v::Vector{Float64}
    vt::Vector{Float64}
    r::Vector{Float64}
    rt::Vector{Float64}
    act::BitVector
    actprev::BitVector
    M::Matrix{Float64}
    xbar::Vector{Float64}
end
PSWork(T::Int, m::Int) = PSWork(T, m, zeros(m), zeros(m), zeros(m), collect(1:m), zeros(T),
    zeros(T), zeros(T), zeros(T), falses(m), falses(m), zeros(T, T), zeros(T))

struct PSResult
    obj::Float64
    fit::Float64
    disp::Float64
    kkt::Float64
    iters::Int
    ok::Bool
end

function _waterfill!(w::Vector{Float64}, a::Vector{Float64}, h::Vector{Float64},
                     perm::Vector{Int})
    m = length(a)
    j0 = 0; amin = Inf
    @inbounds for j in 1:m
        if h[j] > 0 && a[j] < amin
            amin = a[j]; j0 = j
        end
    end
    j0 > 0 || throw(ArgumentError("no admissible donor column"))
    bound = (1.0 + h[j0] * amin) / h[j0]
    bound += 1e-9 * (1.0 + abs(bound))
    nc = 0
    @inbounds for j in 1:m
        if h[j] > 0 && a[j] <= bound
            nc += 1; perm[nc] = j
        end
    end
    if nc <= 64
        @inbounds for i in 2:nc
            j = perm[i]; aj = a[j]; k = i - 1
            while k >= 1 && a[perm[k]] > aj
                perm[k+1] = perm[k]; k -= 1
            end
            perm[k+1] = j
        end
    else
        sort!(view(perm, 1:nc); by=j -> a[j], alg=MergeSort)
    end
    Sh = 0.0; Sha = 0.0; mu = NaN; last = 0
    @inbounds for k in 1:nc
        j = perm[k]
        Sh += h[j]; Sha += h[j] * a[j]
        mu = (1.0 + Sha) / Sh
        last = k
        (k == nc || mu <= a[perm[k+1]]) && break
    end
    fill!(w, 0.0)
    @inbounds for k in 1:last
        j = perm[k]
        w[j] = h[j] * (mu - a[j])
    end
    return mu
end

function _dual!(w, r, ws::PSWork, y, X, d, h, λ, v)
    T, m = size(X)
    a = ws.a
    @inbounds for j in 1:m
        s = 0.0
        for t in 1:T
            s += X[t, j] * v[t]
        end
        a[j] = λ * d[j] - 2.0 * s
    end
    _waterfill!(w, a, h, ws.perm)
    val = 0.0
    @inbounds for t in 1:T
        s = 0.0
        for j in 1:m
            w[j] == 0.0 && continue
            s += X[t, j] * w[j]
        end
        r[t] = y[t] - s
        val += 2.0 * v[t] * y[t] - v[t]^2
    end
    @inbounds for j in 1:m
        w[j] == 0.0 && continue
        val += a[j] * w[j] + w[j]^2 / (2.0 * h[j])
    end
    return val
end

function _newton_matrix!(ws::PSWork, X, h, w)
    T, m = size(X)
    M = ws.M; xb = ws.xbar
    fill!(M, 0.0); fill!(xb, 0.0)
    H = 0.0
    @inbounds for j in 1:m
        w[j] > 0 || continue
        H += h[j]
        for t in 1:T
            xb[t] += h[j] * X[t, j]
        end
    end
    xb ./= H
    @inbounds for j in 1:m
        w[j] > 0 || continue
        for s in 1:T, t in 1:s
            M[t, s] += h[j] * (X[t, j] - xb[t]) * (X[s, j] - xb[s])
        end
    end
    @inbounds for s in 1:T, t in 1:s
        M[t, s] *= 2.0
        M[s, t] = M[t, s]
    end
    @inbounds for t in 1:T
        M[t, t] += 1.0
    end
    return M
end

function ps_kkt(y, X, d, h, λ, w)
    T, m = size(X)
    Xw = zeros(T)
    @inbounds for j in 1:m, t in 1:T
        Xw[t] += X[t, j] * w[j]
    end
    g = zeros(m)
    gmax = 0.0
    @inbounds for j in 1:m
        h[j] > 0 || continue
        s = 0.0
        for t in 1:T
            s += X[t, j] * (Xw[t] - y[t])
        end
        g[j] = 2.0 * s + λ * d[j] + w[j] / h[j]
        gmax = max(gmax, abs(g[j]))
    end
    mu = 0.0
    @inbounds for j in 1:m
        h[j] > 0 && (mu += w[j] * g[j])
    end
    res = abs(sum(w) - 1.0) * (1.0 + gmax)
    @inbounds for j in 1:m
        if h[j] > 0
            if w[j] > 0
                res = max(res, abs(g[j] - mu))
            else
                res = max(res, mu - g[j])
            end
            res = max(res, -w[j] * (1.0 + gmax))
        elseif w[j] != 0
            res = Inf
        end
    end
    return res / (1.0 + gmax)
end

function _residual!(r, y, X, w)
    T, m = size(X)
    @inbounds for t in 1:T
        s = 0.0
        for j in 1:m
            w[j] == 0.0 && continue
            s += X[t, j] * w[j]
        end
        r[t] = y[t] - s
    end
    return r
end

function _polish!(ws::PSWork, y, X, d, h, λ; maxit::Int=500, tol::Float64=1e-12)
    T, m = size(X)
    w = ws.w
    F = [j for j in 1:m if w[j] > 0 && h[j] > 0]
    g = zeros(m)
    nsolve = 0
    for _ in 1:maxit
        nF = length(F)
        nF == 0 && break
        K = zeros(nF + 1, nF + 1); rhs = zeros(nF + 1)
        @inbounds for q in 1:nF
            jq = F[q]
            for p in 1:q
                jp = F[p]
                s = 0.0
                for t in 1:T
                    s += X[t, jp] * X[t, jq]
                end
                K[p, q] = 2.0 * s; K[q, p] = 2.0 * s
            end
            K[q, q] += 1.0 / h[jq]
            K[q, nF+1] = 1.0; K[nF+1, q] = 1.0
            s = 0.0
            for t in 1:T
                s += X[t, jq] * y[t]
            end
            rhs[q] = 2.0 * s - λ * d[jq]
        end
        rhs[nF+1] = 1.0
        sol = K \ rhs
        nsolve += 1
        if any(q -> sol[q] < 0, 1:nF)
            tq = fill(Inf, nF)
            @inbounds for q in 1:nF
                sol[q] < 0 && (tq[q] = w[F[q]] / (w[F[q]] - sol[q]))
            end
            tmin = min(1.0, minimum(tq))
            @inbounds for q in 1:nF
                j = F[q]
                w[j] = tq[q] <= tmin ? 0.0 : max(w[j] + tmin * (sol[q] - w[j]), 0.0)
            end
            filter!(j -> w[j] > 0, F)
            s = sum(w); s > 0 && (w ./= s)
            continue
        end
        @inbounds for q in 1:nF
            w[F[q]] = sol[q]
        end
        _residual!(ws.r, y, X, w)
        gmax = 0.0
        @inbounds for j in 1:m
            h[j] > 0 || continue
            s = 0.0
            for t in 1:T
                s += X[t, j] * ws.r[t]
            end
            g[j] = -2.0 * s + λ * d[j] + w[j] / h[j]
            gmax = max(gmax, abs(g[j]))
        end
        mu = 0.0
        @inbounds for j in F
            mu += w[j] * g[j]
        end
        jv = 0; vmin = -tol * (1.0 + gmax)
        @inbounds for j in 1:m
            (h[j] > 0 && w[j] == 0.0) || continue
            if g[j] - mu < vmin
                vmin = g[j] - mu; jv = j
            end
        end
        jv == 0 && break
        push!(F, jv); sort!(F)
    end
    _residual!(ws.r, y, X, w)
    copyto!(ws.v, ws.r)
    return nsolve
end

function ps_solve!(ws::PSWork, y::AbstractVector{Float64}, X::AbstractMatrix{Float64},
                   d::Vector{Float64}, h::Vector{Float64}, λ::Float64;
                   warm::Bool=false, maxit::Int=200, tol::Float64=1e-8)
    T, m = size(X)
    (ws.T == T && ws.m == m) || throw(DimensionMismatch("workspace size"))
    λ >= 0 || throw(ArgumentError("λ must be non-negative"))
    if !warm
        best = 0; bd = Inf
        @inbounds for j in 1:m
            h[j] > 0 || continue
            if d[j] < bd
                bd = d[j]; best = j
            end
        end
        best > 0 || throw(ArgumentError("no admissible donor column"))
        @inbounds for t in 1:T
            ws.v[t] = y[t] - X[t, best]
        end
    end
    D = _dual!(ws.w, ws.r, ws, y, X, d, h, λ, ws.v)
    ynorm = 1.0 + maximum(abs, y)
    iters = 0
    rhs = zeros(T)
    for it in 1:maxit
        iters = it
        gn = 0.0
        @inbounds for t in 1:T
            rhs[t] = ws.r[t] - ws.v[t]
            gn = max(gn, abs(rhs[t]))
        end
        gn <= 1e-13 * ynorm && break
        @inbounds for j in 1:m
            ws.actprev[j] = ws.w[j] > 0
        end
        M = _newton_matrix!(ws, X, h, ws.w)
        Δ = cholesky(Symmetric(M)) \ rhs
        slope = 2.0 * dot(rhs, Δ)
        slope > 0 || break
        step = 1.0
        accepted = false
        Dt = D
        for _ in 1:60
            @inbounds for t in 1:T
                ws.vt[t] = ws.v[t] + step * Δ[t]
            end
            Dt = _dual!(ws.wt, ws.rt, ws, y, X, d, h, λ, ws.vt)
            if Dt >= D + 1e-4 * step * slope - 1e-15 * (1.0 + abs(D))
                accepted = true
                break
            end
            step *= 0.5
        end
        accepted || break
        ws.v, ws.vt = ws.vt, ws.v
        ws.w, ws.wt = ws.wt, ws.w
        ws.r, ws.rt = ws.rt, ws.r
        improved = Dt - D
        D = Dt
        same = true
        @inbounds for j in 1:m
            if (ws.w[j] > 0) != ws.actprev[j]
                same = false; break
            end
        end
        (same && step == 1.0) && break
        improved <= 1e-15 * (1.0 + abs(D)) && step < 1.0 && break
    end
    sw = sum(ws.w)
    sw > 0 && (ws.w ./= sw)
    _residual!(ws.r, y, X, ws.w)
    kkt = ps_kkt(y, X, d, h, λ, ws.w)
    if !(kkt <= tol)
        iters += _polish!(ws, y, X, d, h, λ)
        kkt = ps_kkt(y, X, d, h, λ, ws.w)
    end
    fit = 0.0
    @inbounds for t in 1:T
        fit += ws.r[t]^2
    end
    disp = 0.0; ridge = 0.0
    @inbounds for j in 1:m
        ws.w[j] == 0.0 && continue
        disp += d[j] * ws.w[j]
        ridge += ws.w[j]^2 / (2.0 * h[j])
    end
    return PSResult(fit + λ * disp + ridge, fit, disp, kkt, iters, kkt <= tol)
end

function ps_solve(y::AbstractVector{<:Real}, X::AbstractMatrix{<:Real}, λ::Real;
                  eps::Real=1e-6, k::AbstractVector{<:Integer}=ones(Int, size(X, 2)),
                  tol::Real=1e-8, maxit::Integer=200)
    yy = Float64.(collect(y)); XX = Float64.(Matrix(X))
    T, m = size(XX)
    length(yy) == T || throw(DimensionMismatch("length(y) != size(X,1)"))
    eps > 0 || throw(ArgumentError("eps must be positive"))
    d = [sum(abs2, view(XX, :, j) .- yy) for j in 1:m]
    h = [k[j] > 0 ? k[j] / (2.0 * eps) : 0.0 for j in 1:m]
    ws = PSWork(T, m)
    res = ps_solve!(ws, yy, XX, d, h, Float64(λ); tol=Float64(tol), maxit=Int(maxit))
    return copy(ws.w), res
end

struct WindowCells
    cols::Vector{Int}
    X::Matrix{Float64}
    cell::Vector{Int}
    members::Vector{Vector{Int}}
    k::Vector{Int}
end

function window_cells(Y::AbstractMatrix{<:Real}, cols)
    N = size(Y, 1)
    cols = collect(Int, cols)
    index = Dict{Vector{Float64},Int}()
    cell = zeros(Int, N)
    members = Vector{Vector{Int}}()
    for i in 1:N
        key = Float64[Y[i, t] + 0.0 for t in cols]
        c = get!(index, key) do
            push!(members, Int[])
            length(members)
        end
        push!(members[c], i)
        cell[i] = c
    end
    C = length(members)
    X = Matrix{Float64}(undef, length(cols), C)
    for c in 1:C, (q, t) in enumerate(cols)
        X[q, c] = Y[members[c][1], t]
    end
    return WindowCells(cols, X, cell, members, length.(members))
end

struct LOOFit
    wc::WindowCells
    lambda::Float64
    eps::Float64
    cells::Vector{Vector{Int}}
    cw::Vector{Vector{Float64}}
    fit::Vector{Float64}
    disp::Vector{Float64}
    kkt::Vector{Float64}
    ok::BitVector
    iters::Vector{Int}
end

loo_phi(f::LOOFit) = f.fit .+ f.lambda .* f.disp

function window_eps(Y::AbstractMatrix{<:Real}, cols, eps_rel::Real)
    Z = Float64.(Y[:, collect(cols)])
    mbar = vec(mean(Z; dims=1))
    S = mean(sum(abs2, Z .- mbar'; dims=2))
    return eps_rel * (S > 0 ? S : 1.0)
end

function loo_path(Y::AbstractMatrix{<:Real}, cols, lambdas::AbstractVector{<:Real};
                  eps_rel::Real=1e-6, tol::Real=1e-8, maxit::Integer=200)
    all(isfinite, Y) || throw(ArgumentError("non-finite outcome"))
    all(>=(0), lambdas) || throw(ArgumentError("λ must be non-negative"))
    N = size(Y, 1)
    N >= 3 || throw(ArgumentError("at least three units required"))
    wc = window_cells(Y, cols)
    T, C = size(wc.X)
    ε = window_eps(Y, cols, eps_rel)
    L = length(lambdas)
    cells = [Vector{Vector{Int}}(undef, N) for _ in 1:L]
    cw = [Vector{Vector{Float64}}(undef, N) for _ in 1:L]
    fit = [zeros(N) for _ in 1:L]; disp = [zeros(N) for _ in 1:L]
    kkt = [zeros(N) for _ in 1:L]; ok = [falses(N) for _ in 1:L]
    iters = [zeros(Int, N) for _ in 1:L]
    hbase = wc.k ./ (2.0 * ε)
    order = sortperm(collect(Float64, lambdas); rev=true)
    ws = PSWork(T, C)
    d = zeros(C); h = zeros(C)
    for i in 1:N
        ci = wc.cell[i]
        y = view(wc.X, :, ci)
        @inbounds for c in 1:C
            s = 0.0
            for t in 1:T
                s += (wc.X[t, c] - y[t])^2
            end
            d[c] = s
        end
        copyto!(h, hbase)
        h[ci] = (wc.k[ci] - 1) / (2.0 * ε)
        if all(==(0.0), h)
            throw(ArgumentError("unit $i has no donor"))
        end
        warm = false
        for li in order
            res = ps_solve!(ws, y, wc.X, d, h, Float64(lambdas[li]);
                            warm=warm, maxit=Int(maxit), tol=Float64(tol))
            warm = true
            nz = findall(>(0.0), ws.w)
            cells[li][i] = nz
            cw[li][i] = ws.w[nz]
            fit[li][i] = res.fit; disp[li][i] = res.disp
            kkt[li][i] = res.kkt; ok[li][i] = res.ok; iters[li][i] = res.iters
        end
    end
    return [LOOFit(wc, Float64(lambdas[l]), ε, cells[l], cw[l], fit[l], disp[l], kkt[l],
                   ok[l], iters[l]) for l in 1:L]
end

function loo_predict(f::LOOFit, v::AbstractVector{<:Real})
    wc = f.wc
    N = length(wc.cell)
    length(v) == N || throw(DimensionMismatch("vector length"))
    csum = zeros(length(wc.k))
    @inbounds for i in 1:N
        csum[wc.cell[i]] += v[i]
    end
    out = zeros(N)
    @inbounds for i in 1:N
        ci = wc.cell[i]
        s = 0.0
        for (q, c) in enumerate(f.cells[i])
            Wc = f.cw[i][q]
            if c == ci
                s += Wc * (csum[c] - v[i]) / (wc.k[c] - 1)
            else
                s += Wc * csum[c] / wc.k[c]
            end
        end
        out[i] = s
    end
    return out
end

function loo_weight_matrix(f::LOOFit)
    wc = f.wc
    N = length(wc.cell)
    W = zeros(N, N)
    for i in 1:N
        ci = wc.cell[i]
        for (q, c) in enumerate(f.cells[i])
            Wc = f.cw[i][q]
            kk = c == ci ? wc.k[c] - 1 : wc.k[c]
            for j in wc.members[c]
                j == i && continue
                W[i, j] += Wc / kk
            end
        end
    end
    return W
end
