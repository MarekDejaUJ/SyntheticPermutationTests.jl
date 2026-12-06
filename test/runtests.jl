using SyntheticPermutationTests, Test, Random, Statistics, LinearAlgebra
const SPT = SyntheticPermutationTests

function panel(rng, N; T=10)
    mu = exp.(0.8 .* randn(rng, N)) .* 3
    u = zeros(N, T)
    u[:, 1] = 0.4 .* randn(rng, N)
    for t in 2:T
        u[:, t] = 0.6 .* u[:, t-1] .+ 0.32 .* randn(rng, N)
    end
    lam = mu .* exp.(u)
    return [log1p(Float64(_pois(rng, lam[i, t]))) for i in 1:N, t in 1:T]
end

function _pois(rng, l)
    k = 0; p = exp(-l); s = p; u = rand(rng)
    while u > s
        k += 1; p *= l / k; s += p
        k > 10_000 && break
    end
    return k
end

function labels(rng, N, n1)
    Z = falses(N)
    Z[randperm(rng, N)[1:n1]] .= true
    return Vector{Bool}(Z)
end

function shift(Y, Z, idx, d; post=7:10)
    Y2 = copy(Y)
    for i in idx
        Z[i] && (Y2[i, post] .+= d)
    end
    return Y2
end

function proj_simplex(v)
    u = sort(v; rev=true); css = cumsum(u)
    rho = findlast(i -> u[i] > (css[i] - 1) / i, 1:length(v))
    return max.(v .- (css[rho] - 1) / rho, 0.0)
end

function ref_solve(y, X, λ, h; iters=200_000)
    m = size(X, 2)
    d = [sum(abs2, X[:, j] .- y) for j in 1:m]
    L = 2 * opnorm(X' * X) + maximum(1 ./ h)
    w = fill(1 / m, m); z = copy(w); t = 1.0
    for _ in 1:iters
        g = 2 .* (X' * (X * z .- y)) .+ λ .* d .+ z ./ h
        wn = proj_simplex(z .- g ./ L)
        tn = (1 + sqrt(1 + 4t^2)) / 2
        z = wn .+ ((t - 1) / tn) .* (wn .- w)
        w = wn; t = tn
    end
    return w
end

@testset "SyntheticPermutationTests" begin
    rng = Xoshiro(20261203)
    N = 60
    Y0 = panel(rng, N)
    Z = labels(rng, N, 15)
    cfg = SPCEConfig(B=499, tau_grid=[0.0, -0.5])

    @testset "weight solver agrees with an independent reference" begin
        r = Xoshiro(11)
        for trial in 1:8
            T, m = 5, 8
            X = log1p.(Float64.(rand(r, 0:6, T, m))) .+ 0.01 .* randn(r, T, m)
            y = log1p.(Float64.(rand(r, 0:6, T))) .+ 0.01 .* randn(r, T)
            λ = [0.0, 0.1, 1.0, 10.0][1 + trial % 4]
            w, res = SPT.ps_solve(y, X, λ; eps=0.05)
            @test res.ok
            @test isapprox(sum(w), 1.0; atol=1e-12) && all(>=(0), w)
            @test maximum(abs.(w .- ref_solve(y, X, λ, fill(10.0, m)))) < 1e-6
        end
    end

    @testset "preparation is label-free and certified" begin
        prep = spce_prepare(Y0; cfg=cfg)
        @test prep.n_failed == 0 && prep.max_kkt <= 1e-8
        @test prep.cfg.post == collect(7:10)
        Yb = shift(Y0, Z, 1:N, 1.0)
        prep_b = spce_prepare(Yb; cfg=cfg)
        @test prep_b.lambda_M == prep.lambda_M && prep_b.lambda_D == prep.lambda_D
        @test SPT.loo_phi(prep_b.fit_M) == SPT.loo_phi(prep.fit_M)
    end

    @testset "test, estimate, interval and combined rule" begin
        r0 = spce(Y0, Z; cfg=cfg, seed="a")
        @test r0.certified
        @test r0.n_failed_holdout == 0
        @test 0 < r0.M.p <= 1 && 0 < r0.D.p <= 1
        @test r0.combined.p == max(r0.M.p, r0.D.p)
        @test r0.combined.ci_lo == min(r0.M.ci_lo, r0.D.ci_lo)
        @test r0.combined.ci_hi == max(r0.M.ci_hi, r0.D.ci_hi)
        @test 0 < r0.fals_M.p <= 1
        Y2 = shift(Y0, Z, 1:N, 2.0)
        r2 = spce(Y2, Z; cfg=cfg, seed="a")
        @test r2.combined.p <= 0.05
        @test abs(r2.M.estimate - 2.0) < 0.5 && abs(r2.D.estimate - 2.0) < 0.5
        @test r2.M.ci_lo < 2.0 < r2.M.ci_hi
    end

    @testset "p-values on a grid of null values equal tests on shifted outcomes" begin
        Y5 = shift(Y0, Z, 1:N, 0.5)
        a = spce(Y0, Z; cfg=cfg, seed="g")
        b = spce(Y5, Z; cfg=SPCEConfig(B=499), seed="g")
        @test a.M.p_tau[2] == b.M.p
        @test a.D.p_tau[2] == b.D.p
        @test a.M.p_tau[1] == a.M.p
    end

    @testset "level under random assignment" begin
        prep = spce_prepare(Y0; cfg=SPCEConfig(B=99, falsification=false))
        sc = spce_scores(prep, Y0)
        r = Xoshiro(5)
        ps = [spce_test(prep, sc, labels(r, N, 15); seed="lv$k").M.p for k in 1:400]
        @test mean(ps .<= 0.10) <= 0.10 + 3 * sqrt(0.09 / 400)
        @test mean(ps .<= 0.05) <= 0.05 + 3 * sqrt(0.0475 / 400)
    end

    @testset "subgroups" begin
        groups = vcat(fill(1, 30), fill(2, 30))
        Zg = vcat(labels(rng, 30, 8), labels(rng, 30, 8))
        one = ones(Int, N)
        s1 = spce_subgroups(Y0, Zg, one; cfg=cfg, seed="s")
        f1 = spce(Y0, Zg; cfg=cfg, seed="s")
        @test s1.M.estimate[1] ≈ f1.M.estimate atol = 1e-10
        @test s1.D.estimate[1] ≈ f1.D.estimate atol = 1e-10
        @test isempty(s1.pairs)
        prep = spce_prepare(Y0; cfg=cfg)
        s = spce_subgroups(Y0, Zg, groups; cfg=cfg, seed="s", prep=prep)
        @test s.certified
        @test s.M.n1 == [8, 8] && s.M.n0 == [22, 22]
        @test s.combined.p == max.(s.M.p, s.D.p)
        @test all(s.M.p_fwer .>= s.M.p .- 1e-12)
        @test 0 < s.combined.p_het[1] <= 1
        Ya = shift(Y0, Zg, 1:30, 0.3)
        Yb = shift(Y0, Zg, 1:30, 0.8)
        Yb2 = shift(Yb, Zg, 31:60, 1.0)
        Ya2 = shift(Ya, Zg, 31:60, 1.0)
        a = spce_subgroups(Ya2, Zg, groups; cfg=SPCEConfig(B=499, tau_grid=[-0.5]), seed="s", prep=prep)
        b = spce_subgroups(Yb2, Zg, groups; cfg=SPCEConfig(B=499), seed="s", prep=prep)
        @test a.M.p_tau[1, 1] == b.M.p[1]
        @test a.D.p_tau[1, 1] == b.D.p[1]
        @test_throws ArgumentError spce_subgroups(Y0, Zg, 2 .* groups; cfg=cfg)
        @test_throws DimensionMismatch spce_subgroups(Y0, Zg[1:10], groups; cfg=cfg)
    end

    @testset "weights without certificate give no test" begin
        bad = SPCEConfig(B=99, maxit=1, kkt_tol=1e-30)
        pb = spce_prepare(Y0; cfg=bad)
        @test pb.n_failed > 0
        r = spce_test(pb, spce_scores(pb, Y0), Z; seed="c")
        @test !r.certified && !r.M.evaluable && !r.D.evaluable
        @test r.M.failure == "solver_certificate" && isnan(r.combined.p)
        groups = vcat(fill(1, 30), fill(2, 30))
        s = spce_subgroups(Y0, Z, groups; cfg=bad, seed="c", prep=pb)
        @test !s.certified && all(isnan, s.combined.p)
    end

    @testset "calibrated combined rule" begin
        S = collect(1.0:100.0)
        a = calibrated_combined(S, S; alpha=0.05, cap=0.10)
        @test a.p == SPT._rank_pvalues(S)[1]
        rev = reverse(S)
        b = calibrated_combined(rev, rev)
        @test b.p == 0.01 && b.m_obs == 0.01 && b.reject
        c = calibrated_combined(rev, S)
        @test c.m_obs == 1.0 && !c.reject
        r = spce(Y0, Z; cfg=SPCEConfig(B=499), seed="cal")
        @test r.matched.design_units == r.differenced.design_units
        @test isfinite(r.calibrated.p) && r.calibrated.c_hat >= 0.05 - 1e-12
        @test r.calibrated.reject == (r.calibrated.p <= 0.05 && r.calibrated.m_obs <= 0.10)
        @test r.matched === r.M && r.differenced === r.D
        q = spce(Y0, Z; cfg=SPCEConfig(B=499, common_labels=false), seed="cal")
        @test isnan(q.calibrated.p)
        @test_throws ArgumentError spce(Y0, Z; cfg=SPCEConfig(B=499, cap=0.01))
    end

    @testset "level of the rules under random assignment" begin
        rl = Xoshiro(77)
        Yl = panel(rl, 40)
        pl = spce_prepare(Yl; cfg=SPCEConfig(B=199, falsification=false))
        sl = spce_scores(pl, Yl)
        rej = zeros(Int, 4); K = 300
        for k in 1:K
            Zk = labels(rl, 40, 10)
            r = spce_test(pl, sl, Zk; seed="lvl$k")
            pm = r.matched.p <= 0.05; pd = r.differenced.p <= 0.05
            rej .+= (pm, pd, pm && pd, r.calibrated.reject)
        end
        @test all(rej ./ K .<= 0.05 + 3 * sqrt(0.05 * 0.95 / K))
        @test rej[4] >= rej[3]
    end

    @testset "differenced weights fitted on centred outcomes" begin
        c = 3.0 .* randn(Xoshiro(9), N)
        Yc = Y0 .+ c
        pa = spce_prepare(Y0; cfg=cfg); pb = spce_prepare(Yc; cfg=cfg)
        @test pb.lambda_D == pa.lambda_D
        @test maximum(abs.(SPT.loo_predict(pb.fit_D, Y0[:, 7]) .- SPT.loo_predict(pa.fit_D, Y0[:, 7]))) < 1e-6
        sa = spce_scores(pa, Y0); sb = spce_scores(pb, Yc)
        @test maximum(abs.(sa.D .- sb.D)) < 1e-6 && maximum(abs.(sa.E .- sb.E)) < 1e-6
        @test maximum(abs.(sa.fD .- sb.fD)) < 1e-6 && maximum(abs.(sa.fE .- sb.fE)) < 1e-6
        raw = SPCEConfig(B=499, demean=false)
        pr = spce_prepare(Y0; cfg=raw)
        λ = pr.lambda_D
        f = SPT.loo_path(Y0, 1:3, [λ]; eps_rel=raw.eps_rel, tol=raw.kkt_tol, maxit=raw.maxit)[1]
        v = Y0[:, 8] .- vec(mean(Y0[:, 4:6]; dims=2))
        @test spce_scores(pr, Y0).D[:, 3] == v .- SPT.loo_predict(f, v)
        r = spce(Y0, Z; cfg=cfg, seed="e")
        @test r.combined_early.p == max(r.matched.p, r.early.p)
        @test 0 < r.early.p <= 1 && 0 < r.check_early.p <= 1
        Y2 = shift(Y0, Z, 1:N, 2.0)
        r2 = spce(Y2, Z; cfg=cfg, seed="e")
        @test abs(r2.early.estimate - 2.0) < 0.5 && r2.combined_early.p <= 0.05
    end

    @testset "early-baseline rules under random assignment" begin
        rl = Xoshiro(78)
        Yl = panel(rl, 40)
        pl = spce_prepare(Yl; cfg=SPCEConfig(B=199, falsification=false))
        sl = spce_scores(pl, Yl)
        rej = zeros(Int, 3); K = 300
        for k in 1:K
            r = spce_test(pl, sl, labels(rl, 40, 10); seed="lve$k")
            pe = r.early.p <= 0.05
            rej .+= (pe, pe && r.matched.p <= 0.05, r.calibrated_early.reject)
        end
        @test all(rej ./ K .<= 0.05 + 3 * sqrt(0.05 * 0.95 / K))
    end

    @testset "blocks and clusters" begin
        blocks = vcat(fill(1, 30), fill(2, 30))
        Zb = vcat(labels(rng, 30, 6), labels(rng, 30, 6))
        r = spce(Y0, Zb; cfg=SPCEConfig(B=199), seed="blk", blocks=blocks)
        @test r.matched.nstrata == 2
        @test sort(vcat(r.matched.design_units...)) == collect(1:60)
        @test all(u -> all(i -> blocks[i] == blocks[u[1]], u), r.matched.design_units)
        clusters = repeat(1:20, inner=3)
        zc = labels(rng, 20, 5)
        Zc = [zc[c] for c in clusters]
        rc = spce(Y0, Zc; cfg=SPCEConfig(B=199), seed="cl", clusters=clusters)
        @test rc.matched.n1U == 5 && rc.matched.n0U == 15
        @test isfinite(rc.matched.p) && isfinite(rc.check_matched.p)
        Zbad = copy(Zc); Zbad[1] = !Zbad[1]
        @test_throws ArgumentError spce(Y0, Zbad; cfg=SPCEConfig(B=199), seed="cl", clusters=clusters)
    end

    @testset "planning" begin
        rp = Xoshiro(5)
        Yp = panel(rp, 40; T=12)
        pw = spce_power(Yp; n1=10, deltas=[0.5, 2.0], draws=4, seed="pw",
                        cfg=SPCEConfig(T_pre=6, B=99, falsification=false))
        @test pw.certified && length(pw.grid) == 4
        @test all(r -> all(0 .<= pw.rate[r] .<= 1), keys(pw.rate))
        @test all(pw.rate[:combined] .<= min.(pw.rate[:matched], pw.rate[:differenced]))
        @test all(pw.rate[:combined_early] .<= min.(pw.rate[:matched], pw.rate[:early]))
    end

    @testset "argument checks" begin
        @test_throws ArgumentError spce(Y0, Z; cfg=SPCEConfig(T_pre=2))
        @test_throws ArgumentError spce(Y0, Z; cfg=SPCEConfig(post=[3, 4]))
        @test_throws DimensionMismatch spce(Y0, Z[1:10]; cfg=cfg)
        @test_throws ArgumentError spce(Y0, falses(N); cfg=cfg)
    end
end
