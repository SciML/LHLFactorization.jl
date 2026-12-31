using LHLFactorization, LinearAlgebra, StableRNGs, Test

include("fixtures/complex.jl")

bwd(W, x, b) = norm(b - W * x, Inf) / (opnorm(W, Inf) * norm(x, Inf) + norm(b, Inf))

@testset "reduction reconstructs J" begin
    # 600 and 1030 take the blocked path by default; 1030 (and 128, 200) pad `fstore`
    for n in (1, 2, 3, 4, 17, 80, 128, 200, 301, 600, 1030), balance in (true, false)
        J = randn(StableRNG(n), n, n)
        ws = lhl(J; balance)
        Z = Matrix{Float64}(I, n, n)
        Zi = Matrix{Float64}(I, n, n)
        for j in 1:n
            applyZ!(view(Z, :, j), ws)
            applyZinv!(view(Zi, :, j), ws)
        end
        @test Z * Zi ≈ I
        H = triu(ws.factors, -1)
        @test Z * H * Zi ≈ J
        @test all(abs.(tril(ws.factors, -2)) .<= 1)   # partial pivoting bounds multipliers
    end
end

@testset "shifted solves" begin
    for n in (1, 2, 3, 5, 40, 129, 260)
        J = randn(StableRNG(n), n, n)
        b = randn(StableRNG(n + 7), n)
        ws = lhl(J)
        for (σ, τ) in ((1.0, 0.0), (1.0, -1.0e-8), (1.0, -0.05), (1.0, 1.7), (0.0, 1.0), (-3.0, 2.0))
            iszero(σ) && iszero(τ) && continue
            W = σ * I + τ * J
            rank(Matrix(W)) == n || continue
            lhl_shift!(ws, σ, τ)
            @test lhl_ldiv!(copy(b), ws) ≈ Matrix(W) \ b rtol = 1.0e-9
        end
    end
end


@testset "adjoint solves reuse the reduction" begin
    # tie-heavy matrices exercise the interchange branches; the cond guard keeps the
    # rtol-1e-9 comparison meaningful when a tie shift lands near singular
    for n in (1, 2, 3, 5, 40, 129, 256, 600), balance in (true, false), tie in (false, true)
        rng = StableRNG(97n + 2tie + balance)
        J = tie ? Float64.(rand(rng, -2:2, n, n)) : randn(rng, n, n)
        b = randn(rng, n)
        ws = lhl(J; balance)
        for (σ, τ) in ((1.0, -0.05), (-3.0, 2.0))
            W = Matrix(σ * I + τ * J)
            lhl_shift!(ws, σ, τ)
            (ws.info == 0 && cond(W, 1) < 1.0e6) || continue
            @test lhl_ldivH!(copy(b), ws) ≈ W' \ b rtol = 1.0e-9
            @test lhl_ldivH!(view(copy(b), :), ws) ≈ W' \ b rtol = 1.0e-9
            @test lhl_ldivH!(complex.(b), ws) ≈ W' \ b rtol = 1.0e-9
        end
        wc = lhl(J; balance, shift = ComplexF64)
        bc = complex_randn(rng, ComplexF64, n)
        for (σ, τ) in ((0.4 + 0.7im, -1.0), (1.0, -0.05 + 0.3im))
            W = Matrix(σ * I + τ * J)
            lhl_shift!(wc, σ, τ)
            (wc.info == 0 && cond(W, 1) < 1.0e6) || continue
            @test lhl_ldivH!(copy(bc), wc) ≈ W' \ bc rtol = 1.0e-9
        end
        if !tie
            Jc = complex_randn(rng, ComplexF64, n, n)
            wz = lhl(Jc; balance)
            γ = 0.2 + 0.3im
            lhl_shift!(wz, 1, -γ)
            W = Matrix(I - γ * Jc)
            if wz.info == 0 && cond(W, 1) < 1.0e6
                @test lhl_ldivH!(copy(bc), wz) ≈ W' \ bc rtol = 1.0e-9
            end
        end
    end
    ws = lhl(Matrix{Float64}(I, 8, 8))
    lhl_shift!(ws, 1, -0.1)
    sh = LHLShift{ComplexF64}(ws)
    lhl_shift!(sh, ws, 1, -0.1 + 0.2im)
    @test_throws DimensionMismatch lhl_ldivH!(zeros(9), ws)
    @test_throws DimensionMismatch applyZH!(zeros(7), ws)
    @test_throws DimensionMismatch applyZinvH!(zeros(9), ws)
    @test_throws DimensionMismatch lhl_ldivH!(zeros(ComplexF64, 3), LHLShift{ComplexF64}(3), ws)
    @test_throws ArgumentError lhl_ldivH!(zeros(8), sh, ws)
end

@testset "applyZH!/applyZinvH! against the dense Z: $T" for T in (Float64, Float32, ComplexF64)
    # 725 puts the Float64 packed multipliers above the x86-64 tiling limit (aarch64 always tiles)
    for n in (1, 2, 3, 5, 40, 129, 256, 600, 725)
        J = fixture_randn(StableRNG(n), T, n, n)
        ws = lhl(J)
        Z = Matrix{T}(I, n, n)
        for j in 1:n
            applyZ!(view(Z, :, j), ws)
        end
        v = fixture_randn(StableRNG(n + 3), T, n)
        rt = 200 * n * eps(real(T))
        @test applyZH!(copy(v), ws) ≈ Z' * v rtol = rt
        # the inverse comparisons carry κ(Z); skip when that drowns the precision
        ti = 500 * cond(Z, 1) * n * eps(real(T))
        if ti < 1.0e-2
            @test applyZinvH!(copy(v), ws) ≈ Matrix(Z') \ v rtol = ti
            @test applyZH!(applyZinvH!(copy(v), ws), ws) ≈ v rtol = ti
        end
        # the generic in-place path (eltype ≠ T) must agree with the packed one
        if T <: Real
            @test applyZH!(complex.(v), ws) ≈ applyZH!(copy(v), ws) rtol = rt
            @test applyZinvH!(complex.(v), ws) ≈ applyZinvH!(copy(v), ws) rtol = rt
        end
    end
end

@testset "buffered adjoint sweeps agree with the generic ones: $T" for T in (Float64, Float32)
    # The packed adjoint sweeps `_lhl_z(inv)sweepH_buf!` must match the width-agnostic
    # generic `_lhl_z(inv)sweepH!` on every ISA.  The descending back substitution folds
    # a group's four coupling rows from registers as if they were the first SIMD vector,
    # which only holds when a vector spans ≥ 4 lanes; on a 128-bit target `Float64` has 2,
    # so this guards that width < 4 path.  Sizes cross G = 0/1/≥2 groups and the tiling
    # limit (725 Float64 / 1030 both above 2 MiB).
    LHL = LHLFactorization
    for n in (1, 2, 3, 5, 6, 9, 10, 13, 40, 129, 331, 725, 1030)
        J = randn(StableRNG(n), T, n, n)
        b = randn(StableRNG(n + 5), T, n)
        ws = lhl(J)
        Lp = ws.Lp
        for (gen!, buf!) in (
                (LHL._lhl_zsweepH!, LHL._lhl_zsweepH_buf!),
                (LHL._lhl_zinvsweepH!, LHL._lhl_zinvsweepH_buf!),
            )
            g = copy(b)
            gen!(g, Lp, n)
            y = zeros(T, n + 2 * LHL._lhl_tilew(T))
            copyto!(view(y, 1:n), b)
            buf!(y, 0, Lp, n)
            # the two differ only in summation order (SIMD tree vs sequential), O(n)·eps;
            # the width < 4 fold bug this guards against was instead O(1)
            @test view(y, 1:n) ≈ g rtol = 200 * n * eps(T)
        end
    end
end

@testset "explicit adjoint sweeps agree across vector widths: $T" for T in (Float64, Float32)
    # The descending adjoint sweep pipelines each group's dot around the previous head and
    # folds the four rows that head produces in from registers; how many vectors those rows
    # span depends on the width (16 B on aarch64, 32 B on x86-64), so every width is run
    # here on every machine, against the workspace's own width.
    LHL = LHLFactorization
    W0 = LHL._lhl_tilew(T)
    pad = 16
    sweep(f, W, Lp, v, n) = f(Val(W), vcat(v, zeros(T, pad)), 0, Lp, n)[1:n]
    for n in (5, 12, 13, 21, 40, 129, 256, 725, 1030)
        J = randn(StableRNG(n), T, n, n)
        ws = lhl(J)
        v = randn(StableRNG(n + 3), T, n)
        up0 = sweep(LHL._lhl_zsweepH_buf!, W0, ws.Lp, v, n)
        dn0 = sweep(LHL._lhl_zinvsweepH_buf!, W0, ws.Lp, v, n)
        rt = 20 * n * eps(T)   # measured differences are below 0.15 n·eps
        for W in (2, 4, 8, 16)
            Lp = Vector{T}(undef, LHL._lhl_lpack_len(n, W))
            LHL._lhl_lpack!(Lp, ws.factors, n, Val(W))
            @test sweep(LHL._lhl_zsweepH_buf!, W, Lp, v, n) ≈ up0 rtol = rt
            dn = sweep(LHL._lhl_zinvsweepH_buf!, W, Lp, v, n)
            # the inverse sweeps differ by rounding order amplified by κ(L); the round trip
            # through the forward sweep removes the amplification of the reference
            @test sweep(LHL._lhl_zsweepH_buf!, W0, ws.Lp, dn, n) ≈ v rtol = rt
            @test dn ≈ dn0 rtol = rt
        end
    end
end

@testset "leading dimension of fstore" begin
    # the padding rule: 32-byte aligned columns, no m ≤ 16 multiple of the stride within
    # 128 bytes of a 4 KiB multiple, never more than a few columns of padding — and the search
    # must end for every element size (256-byte elements cannot satisfy the m = 16 clause at
    # all; zero-size elements must not divide by zero)
    LHL = LHLFactorization
    for T in (Float64, Float32, ComplexF64, ComplexF32, Float16), n in (1, 64, 65, 66, 100, 249, 256, 499, 500, 512, 1000, 1024, 1030, 2048, 4097)
        ld = LHL._lhl_ld(n, T)
        @test ld >= n
        n <= 64 && (@test ld == n; continue)
        sz = sizeof(T)
        @test (ld * sz) % 32 == 0
        @test (ld - n) * sz < 256          # worst cases 31/63/15/127 columns for 8/4/16/2-byte elements
        for m in 1:16
            r = (m * ld * sz) % 4096
            @test min(r, 4096 - r) >= 128
        end
    end
    t = @elapsed for n in (65, 300, 1024)
        @test LHL._lhl_ld(n, NTuple{32, Float64}) >= n      # 256-byte elements
        @test LHL._lhl_ld(n, NTuple{5, Float64}) >= n       # 40-byte elements
        @test LHL._lhl_ld(n, Nothing) == n                  # sizeof 0
        @test LHL._lhl_ld(n, BigFloat) >= n                 # not isbits: pointer size
    end
    @test t < 5
end

@testset "explicit-vector solve kernels agree with the generic ones" begin
    # 725 (Float64) and 1030 (both) put the packed multipliers above the x86-64 tiling limit
    for T in (Float64, Float32), n in (3, 7, 33, 130, 331, 500, 725, 1030)
        J = randn(StableRNG(n), T, n, n)
        b = randn(StableRNG(n + 7), T, n)
        ws = lhl(J)
        lhl_shift!(ws, 1, -0.05)
        W = I - T(0.05) * J
        x = lhl_ldiv!(copy(b), ws)                    # Vector{T}: explicit kernels
        y = lhl_ldiv!(view(copy(b), :), ws)          # view, same eltype: buffered generic path
        z = lhl_ldiv!(complex.(b), ws)               # other eltype: in-place generic path
        for v in (x, y, z)
            # past n ≈ 500 the Float32 forward error (κ(W)·eps) exceeds 1e-3 for any solver
            # and the backward error carries κ(Z) past 50 eps; the three paths must still
            # agree with each other there
            (T == Float64 || n <= 500) && @test v ≈ W \ b rtol = (T == Float32 ? 1.0e-3 : 1.0e-9)
            @test bwd(W, v, b) < (n <= 500 ? 50 * eps(T) : 2 * bwd(W, x, b) + eps(T))
        end
        @test_throws DimensionMismatch lhl_ldiv!(zeros(T, n + 1), ws)
        @test_throws DimensionMismatch applyZ!(zeros(T, n - 1), ws)
    end
end

@testset "blocked reduction agrees with the unblocked one" begin
    LHL = LHLFactorization
    function reduce_both(J::AbstractMatrix{T}, balance) where {T}
        n = size(J, 1)
        wb = LHLWorkspace{T}(n)
        copyto!(wb.factors, J)
        balance ? LHL._lhl_balance!(wb.factors, wb.scale, wb.iscale) : fill!(wb.scale, 1)
        wu = deepcopy(wb)
        LHL._lhl_reduce_blocked!(LHL.LHLSerial(), wb.factors, wb.ipiv, wb.Ht, wb.work, wb.pack, LHL._lhl_panel_width(n))
        LHL._lhl_reduce_unblocked!(wu.factors, wu.ipiv)
        return wb, wu
    end
    for T in (Float64, ComplexF64), n in (160, 163, 200, 257), balance in (true, false)
        J = fixture_randn(StableRNG(n), T, n, n)
        wb, wu = reduce_both(J, balance)
        @test wb.ipiv == wu.ipiv
        @test wb.factors ≈ wu.factors
        # |re| + |im| pivoting bounds a complex multiplier's modulus by √2, a real one by 1
        @test all(abs.(tril(wb.factors, -2)) .<= (T <: Complex ? sqrt(2) : 1) + 4 * eps())
        ws = lhl(J; balance)
        @test ws.ipiv == wb.ipiv
        @test ws.factors ≈ wb.factors
        b = fixture_randn(StableRNG(n + 1), T, n)
        for (σ, τ) in ((1.0, -0.05), (0.0, 1.0))
            lhl_shift!(ws, σ, τ)
            @test lhl_ldiv!(copy(b), ws) ≈ (σ * I + τ * J) \ b rtol = 1.0e-8
        end
    end
    # exact zeros and ties exercise the zero-pivot and column-interchange branches
    wb, wu = reduce_both(Float64.(rand(StableRNG(9), -1:1, 150, 150)), true)
    @test wb.ipiv == wu.ipiv
    @test wb.factors ≈ wu.factors
end

@testset "complex panel GEMV with a zero tail multiplier" begin
    A = ComplexF64[i - j + im * (i + j) for i in 1:6, j in 1:6]
    A[6, 1] = 0
    w = zeros(ComplexF64, 6)
    pack = similar(w, size(A, 2) + 8)
    LHLFactorization._lhl_gemv_panel!(LHLFactorization.LHLSerial(), 1, w, A, pack, 1, 2, 6, 2, 6)
    @test w[2:6] == A[2:6, 2:6] * A[2:6, 1]
end

@testset "workspace reuse across shifts and Jacobians" begin
    n = 50
    J = randn(StableRNG(3), n, n)
    b = randn(StableRNG(4), n)
    ws = lhl(J)
    for γ in (0.02, 1.0e-6, 5.0, 0.02)
        lhl_shift!(ws, 1, -γ)
        @test lhl_ldiv!(copy(b), ws) ≈ Matrix(I - γ * J) \ b rtol = 1.0e-9
    end
    J2 = randn(StableRNG(5), n, n)
    lhl!(ws, J2)
    lhl_shift!(ws, 1, -0.3)
    @test lhl_ldiv!(copy(b), ws) ≈ Matrix(I - 0.3 * J2) \ b rtol = 1.0e-9
    # a workspace can be resized onto a different n
    J3 = randn(StableRNG(6), 2n, 2n)
    lhl!(ws, J3)
    lhl_shift!(ws, 1, -0.3)
    b3 = randn(StableRNG(7), 2n)
    @test lhl_ldiv!(copy(b3), ws) ≈ Matrix(I - 0.3 * J3) \ b3 rtol = 1.0e-9
end

# The shift as it was before the fused-row pass: one elimination step per pass over the
# pending row, on a plain n×n `Gt`.  The fused kernel and the planar complex storage must
# reproduce it bit for bit — same pivots, same rounding — on random matrices and on ones full
# of exact ties and zero pivots.
function _lhl_shift_ref!(Gt::Matrix{T}, swap, rdiag, Ht, σ, τ) where {T}
    n = size(Gt, 1)
    r = Vector{T}(undef, n)
    σ = convert(T, σ)
    τ = convert(T, τ)
    @inbounds begin
        @simd for j in 1:n
            r[j] = τ * Ht[j, 1]
        end
        r[1] += σ
        info = 0
        for k in 1:(n - 1)
            a = r[k]
            b = τ * Ht[k, k + 1]
            if LHLFactorization._lhl_pivmag(b) > LHLFactorization._lhl_pivmag(a)
                swap[k] = true
                Gt[k, k] = b
                l = a / b
                Gt[k, k + 1] = l
                @simd for j in (k + 1):n
                    g = τ * Ht[j, k + 1]
                    Gt[j, k] = g
                    r[j] -= l * g
                end
                Gt[k + 1, k] += σ
                r[k + 1] -= l * σ
            else
                swap[k] = false
                Gt[k, k] = a
                if iszero(a)
                    info == 0 && (info = k)
                    l = zero(T)
                else
                    l = b / a
                end
                Gt[k, k + 1] = l
                @simd for j in (k + 1):n
                    rj = r[j]
                    Gt[j, k] = rj
                    r[j] = τ * Ht[j, k + 1] - l * rj
                end
                r[k + 1] += σ
            end
        end
        Gt[n, n] = r[n]
        swap[n] = false
        iszero(Gt[n, n]) && info == 0 && (info = n)
        @simd for j in 1:n
            rdiag[j] = inv(Gt[j, j])
        end
    end
    return info
end
# Everything the solve reads: U (Gt[j, k], j ≥ k), the multipliers Gt[k, k+1], swap, rdiag, info.
function ref_state(Ht::AbstractMatrix, ::Type{T}, σ, τ) where {T}
    n = size(Ht, 1)
    Gt = zeros(T, n, n)
    swap = Vector{Bool}(undef, n)
    rdiag = Vector{T}(undef, n)
    info = _lhl_shift_ref!(Gt, swap, rdiag, Ht, σ, τ)
    U = [Gt[j, k] for k in 1:n for j in k:n]
    l = [Gt[k, k + 1] for k in 1:(n - 1)]
    return (U, l, swap, rdiag, info)
end
function shift_state(sh::LHLShift{TG}) where {TG}
    n = sh.n
    gt(j, k) = LHLFactorization._lhl_get(TG, sh.Gt, sh.po, j, k)
    U = [gt(j, k) for k in 1:n for j in k:n]
    l = [gt(k, k + 1) for k in 1:(n - 1)]
    return (U, l, copy(sh.swap), copy(sh.rdiag), sh.info)
end
same_state(a, b) = all(x === y for (u, v) in zip(a, b) for (x, y) in zip(u, v))
tie_matrix(rng, T, n) = T.(rand(rng, -2:2, n, n))
@testset "shift matches the reference implementation: $T" for T in (Float64, Float32, ComplexF64)
    rng = StableRNG(31)
    ns = T <: Real ? vcat(1:300, [511, 512, 513, 520, 640, 768, 1000, 1024]) : vcat(1:120, [511, 512, 520])
    for n in ns, tie in (false, true)
        J = tie ? tie_matrix(rng, T, n) : fixture_randn(rng, T, n, n)
        ws = lhl(J)
        for (σ, τ) in ((1, -0.1), (0, 1), (1, -3), (2, 0), (0, 0))
            lhl_shift!(ws, σ, τ)
            @test same_state(ref_state(ws.Ht, T, σ, τ), shift_state(ws.shift))
        end
    end
    # the fused kernels below their size threshold, all row counts, plus the tie/zero cases
    for n in 1:80, tie in (false, true), R in (1, 2, 3, 4)
        J = tie ? tie_matrix(rng, T, n) : fixture_randn(rng, T, n, n)
        ws = lhl(J)
        for (σ, τ) in ((1, -0.1), (0, 1), (2, 0))
            ws.info = LHLFactorization._lhl_shift_fused!(Val(R), ws.shift, ws, T(σ), T(τ))
            @test same_state(ref_state(ws.Ht, T, σ, τ), shift_state(ws.shift))
        end
    end
end

# A complex shift on a real reduction: `Gt` is planar, `Ht` real.  Against the reference
# on the same real `Ht` promoted to complex, bit for bit.
@testset "complex shift on a real reduction matches the reference" begin
    rng = StableRNG(32)
    for n in vcat(1:100, [255, 256, 511, 512, 520, 700]), tie in (false, true)
        J = tie ? tie_matrix(rng, Float64, n) : randn(rng, n, n)
        ws = lhl(J; shift = ComplexF64)
        for (σ, τ) in ((0.4 + 0.7im, -1), (1, -0.1 + 0.2im), (0, 1im), (2im, 0), (0, 0))
            lhl_shift!(ws, σ, τ)
            @test same_state(ref_state(ws.Ht, ComplexF64, σ, τ), shift_state(ws.shift))
        end
        if n <= 80
            for R in (1, 2, 3, 4)
                σ, τ = 0.4 + 0.7im, -1.0 + 0im
                ws.info = LHLFactorization._lhl_shift_fused!(Val(R), ws.shift, ws, σ, τ)
                @test same_state(ref_state(ws.Ht, ComplexF64, σ, τ), shift_state(ws.shift))
            end
        end
    end
end

@testset "singular shift is reported, not thrown" begin
    ws = lhl([1.0 0.0; 0.0 2.0])
    lhl_shift!(ws, 1, -1.0)          # I - J is singular in the first coordinate
    @test ws.info != 0
end

@testset "complex" begin
    n = 30
    J = complex_randn(StableRNG(13), ComplexF64, n, n)
    b = complex_randn(StableRNG(14), ComplexF64, n)
    γ = 0.2 + 0.3im
    ws = lhl(J)
    lhl_shift!(ws, 1, -γ)
    @test lhl_ldiv!(copy(b), ws) ≈ Matrix(I - γ * J) \ b rtol = 1.0e-9
end

@testset "complex shifts on a real reduction" begin
    setprecision(BigFloat, 128) do
        for n in (1, 2, 3, 5, 40, 129, 260, 600)
            J = randn(StableRNG(n), n, n)
            b = complex_randn(StableRNG(n + 7), ComplexF64, n)
            ws = lhl(J; shift = ComplexF64)
            @test ws isa LHLWorkspace{Float64, Float64, ComplexF64}
            wf = lhl(complex.(J))
            for (σ, τ) in ((0.4 + 0.7im, -1.0), (1.0, -0.05 + 0.3im), (0.0, 1im), (-3.0 + 2im, 2.0 - 1im), (1.0, -0.05))
                W = σ * I + τ * J
                lhl_shift!(ws, σ, τ)
                x = lhl_ldiv!(copy(b), ws)
                @test x ≈ Matrix(W) \ b rtol = 1.0e-9
                lhl_shift!(wf, σ, τ)
                xf = lhl_ldiv!(copy(b), wf)
                @test x ≈ xf rtol = 1.0e-9
                # forward errors of the real and the complex reduction are comparable (measured
                # 0.5–3× of each other on these matrices)
                if n <= 129
                    xref = (big(σ) * I + big(τ) * big.(J)) \ big.(b)
                    err(v) = Float64(norm(v - xref) / norm(xref))
                    @test err(x) <= 10 * err(xf) + 100 * eps()
                end
                # refinement with the complex system matrix
                y = lhl_refine!(copy(x), Matrix(W), b, ws, 1)
                @test bwd(Matrix(W), y, b) <= 2 * bwd(Matrix(W), x, b) + eps()
                @test bwd(Matrix(W), y, b) < 50 * eps()
            end
        end
    end
    # a resolvent sweep, (sI - A)⁻¹b over a set of s
    n = 80
    A = randn(StableRNG(80), n, n)
    b = complex_randn(StableRNG(81), ComplexF64, n)
    ws = lhl(A; shift = ComplexF64)
    for s in (0.1 + 1im, 2.0 - 3im, 1im, -0.5 + 0.01im)
        lhl_shift!(ws, s, -1)
        @test lhl_ldiv!(copy(b), ws) ≈ (s * I - A) \ b rtol = 1.0e-9
    end
    # Radau-like use: a real and a complex shift held together against one reduction
    J = randn(StableRNG(90), n, n)
    br = randn(StableRNG(91), n)
    bc = complex_randn(StableRNG(92), ComplexF64, n)
    ws = lhl(J)
    sh = LHLShift{ComplexF64}(ws)
    @test sh isa LHLShift{ComplexF64, Float64}
    for (γ, γc) in ((0.1, 0.05 + 0.1im), (0.2, 0.1 - 0.3im))
        lhl_shift!(ws, 1, -γ)
        lhl_shift!(sh, ws, 1, -γc)
        @test lhl_ldiv!(copy(br), ws) ≈ (I - γ * J) \ br rtol = 1.0e-9
        @test lhl_ldiv!(copy(bc), sh, ws) ≈ (I - γc * J) \ bc rtol = 1.0e-9
        @test lhl_ldiv!(copy(bc), ws) ≈ (I - γ * J) \ bc rtol = 1.0e-9    # complex rhs, real shift
        @test lhl_refine!(lhl_ldiv!(copy(bc), sh, ws), I - γc * J, bc, sh, ws, 1) ≈ (I - γc * J) \ bc rtol = 1.0e-12
        @test ws.info == 0 && sh.info == 0 && sh.σ == 1 && sh.τ == -γc
    end
    # the shift resizes with the workspace
    J2 = randn(StableRNG(93), 2n, 2n)
    b2 = complex_randn(StableRNG(94), ComplexF64, 2n)
    lhl!(ws, J2)
    lhl_shift!(sh, ws, 1, -0.3im)
    @test lhl_ldiv!(copy(b2), sh, ws) ≈ (I - 0.3im * J2) \ b2 rtol = 1.0e-9
    # a real x cannot receive a complex solution; a real shift state cannot take a complex shift
    @test_throws ArgumentError lhl_ldiv!(ones(2n), sh, ws)
    @test_throws ArgumentError lhl_shift!(ws, 1, -0.3im)
    @test_throws ArgumentError lhl_shift!(LHLShift{ComplexF64}(3), lhl(Matrix{Float32}(I, 3, 3)), 1, 1)
    @test_throws ArgumentError LHLWorkspace{Float64}(3; shift = Float32)
    @test_throws DimensionMismatch lhl_ldiv!(copy(b2), LHLShift{ComplexF64}(n), ws)
    lhl_shift!(ws, 1 + 0im, -0.3 + 0im)         # complex with zero imaginary parts is fine
    @test lhl_ldiv!(copy(b2), ws) ≈ (I - 0.3 * J2) \ b2 rtol = 1.0e-9
    # singular complex shift is reported
    wd = lhl([1.0 0.0; 0.0 2.0]; shift = ComplexF64)
    lhl_shift!(wd, -1im, 1im)                   # i(J - I)
    @test wd.info != 0
    # Float32 and a generic element type
    J32 = randn(StableRNG(95), Float32, 70, 70)
    b32 = complex_randn(StableRNG(96), ComplexF32, 70)
    w32 = lhl(J32; shift = ComplexF32)
    lhl_shift!(w32, 0.4f0 + 0.7f0im, -1)
    @test lhl_ldiv!(copy(b32), w32) ≈ ((0.4f0 + 0.7f0im) * I - J32) \ b32 rtol = 1.0e-3
    Jb = big.(randn(StableRNG(97), 20, 20))
    bb = Complex{BigFloat}.(complex_randn(StableRNG(98), ComplexF64, 20))
    wb = lhl(Jb; shift = Complex{BigFloat})
    lhl_shift!(wb, 0.4 + 0.7im, -1)
    @test lhl_ldiv!(copy(bb), wb) ≈ ((0.4 + 0.7im) * I - Jb) \ bb rtol = 1.0e-9
end

@testset "pivoting is what makes it work" begin
    # Every multiplier is bounded by 1, so the reduction cannot blow up the way an
    # unpivoted one does. Checked here on the matrix families that break without it.
    n = 100
    mats = Dict(
        "randn" => randn(StableRNG(1), n, n),
        "wilkinson" => [
            i == j ? 1.0 : (j == n ? 1.0 : (i > j ? -1.0 : 0.0))
                for i in 1:n, j in 1:n
        ],
        "graded" => Diagonal(10.0 .^ range(-8, 8, n)) * randn(StableRNG(3), n, n) *
            Diagonal(10.0 .^ range(8, -8, n)),
    )
    b = randn(StableRNG(42), n)
    for (name, J) in mats
        ws = lhl(J)
        @test maximum(abs, tril(ws.factors, -2)) <= 1 + eps()
        for γ in (1.0e-3, 1.0, 1.0e3)
            lhl_shift!(ws, 1, -γ)
            ws.info == 0 || continue
            x = lhl_ldiv!(copy(b), ws)
            W = Matrix(I - γ * J)
            lhl_refine!(x, W, b, ws, 1)
            @test bwd(W, x, b) < 1.0e-13
        end
    end
end

@testset "refinement recovers backward error where κ(Z) is enormous" begin
    # Strictly upper triangular with a tiny corner: every pivot of the reduction is near
    # zero, κ(Z) reaches 1e10, and the unrefined solve loses ~8 digits.
    n = 60
    J = triu(randn(StableRNG(17), n, n), 1)
    J[n, 1] = 1.0e-8
    b = randn(StableRNG(18), n)
    γ = 0.5
    W = Matrix(I - γ * J)
    ws = lhl(J)
    lhl_shift!(ws, 1, -γ)
    raw = lhl_ldiv!(copy(b), ws)
    refined = lhl_refine!(copy(raw), W, b, ws, 1)
    @test bwd(W, refined, b) <= bwd(W, raw, b)
    @test bwd(W, refined, b) < 1.0e-13
end


@testset "adjoint refinement reduces the residual" begin
    n = 60
    J = triu(randn(StableRNG(17), n, n), 1)
    J[n, 1] = 1.0e-8
    b = randn(StableRNG(18), n)
    γ = 0.5
    W = Matrix(I - γ * J)
    ws = lhl(J)
    lhl_shift!(ws, 1, -γ)
    raw = lhl_ldivH!(copy(b), ws)
    refined = lhl_refineH!(copy(raw), W, b, ws, 1)
    @test bwd(W', refined, b) <= bwd(W', raw, b)
    @test bwd(W', refined, b) < 1.0e-13
    γc = 0.1 - 0.3im
    sh = LHLShift{ComplexF64}(ws)
    lhl_shift!(sh, ws, 1, -γc)
    Wc = Matrix(I - γc * J)
    bc = complex_randn(StableRNG(19), ComplexF64, n)
    xc = lhl_ldivH!(copy(bc), sh, ws)
    @test bwd(Wc', lhl_refineH!(copy(xc), Wc, bc, sh, ws, 1), bc) < 50 * eps()
end

@testset "allocation-free once the workspace exists" begin
    n = 64
    J = randn(StableRNG(21), n, n)
    b = randn(StableRNG(22), n)
    ws = lhl(J)
    x = copy(b)
    lhl_shift!(ws, 1, -0.3)
    lhl_ldiv!(x, ws)
    @test @allocated(lhl_shift!(ws, 1, -0.4)) == 0
    @test @allocated(lhl_ldiv!(x, ws)) == 0
    for (T, m) in ((Float64, 512), (Float64, 520), (Float32, 520), (Float32, 1024))   # fused shift
        wsm = lhl(randn(StableRNG(m), T, m, m))
        lhl_shift!(wsm, 1, -0.3)
        @test @allocated(lhl_shift!(wsm, 1, -0.4)) == 0
    end
    for m in (64, 520)   # complex shift on a real reduction, built in and held separately
        Jm = randn(StableRNG(m), m, m)
        wc = lhl(Jm; shift = ComplexF64)
        sh = LHLShift{ComplexF64}(wc)
        Wc = (0.4 + 0.7im) * I - Jm
        xc = complex_randn(StableRNG(m + 1), ComplexF64, m)
        bc = copy(xc)
        lhl_shift!(wc, 0.4 + 0.7im, -1)
        lhl_shift!(sh, wc, 0.4 + 0.7im, -1)
        lhl_ldiv!(xc, wc)
        lhl_ldiv!(xc, sh, wc)
        lhl_refine!(xc, Wc, bc, wc, 1)
        lhl_refine!(xc, Wc, bc, sh, wc, 1)
        sc = complex(Jm[1, 1], Jm[2, 1])   # a runtime value, not a constant-folded literal
        @test @allocated(lhl_shift!(wc, sc, -1)) == 0
        @test @allocated(lhl_shift!(sh, wc, sc, -1)) == 0
        @test @allocated(lhl_shift!(wc, sc, 1 - sc)) == 0
        @test @allocated(lhl_ldiv!(xc, wc)) == 0
        @test @allocated(lhl_ldiv!(xc, sh, wc)) == 0
        @test @allocated(lhl_refine!(xc, Wc, bc, wc, 1)) == 0
        @test @allocated(lhl_refine!(xc, Wc, bc, sh, wc, 1)) == 0
        @test @allocated(lhl!(wc, Jm)) == 0
    end
    for m in (64, 520)   # adjoint entry points, real and complex shift, runtime values
        Jm = randn(StableRNG(m + 5), m, m)
        wr = lhl(Jm)
        g = abs(Jm[1, 1])
        lhl_shift!(wr, 1, -g)
        Wr = Matrix(I - g * Jm)
        br = randn(StableRNG(m + 7), m)
        xr = copy(br)
        lhl_ldivH!(xr, wr); applyZH!(xr, wr); applyZinvH!(xr, wr)
        lhl_refineH!(xr, Wr, br, wr, 1)
        @test @allocated(lhl_ldivH!(xr, wr)) == 0
        @test @allocated(applyZH!(xr, wr)) == 0
        @test @allocated(applyZinvH!(xr, wr)) == 0
        @test @allocated(lhl_refineH!(xr, Wr, br, wr, 1)) == 0
        shc = LHLShift{ComplexF64}(wr)
        gc = complex(Jm[1, 1], Jm[2, 1])
        lhl_shift!(shc, wr, 1, -gc)
        Wc2 = Matrix(I - gc * Jm)
        bc2 = complex_randn(StableRNG(m + 9), ComplexF64, m)
        xc2 = copy(bc2)
        lhl_ldivH!(xc2, shc, wr)
        lhl_refineH!(xc2, Wc2, bc2, shc, wr, 1)
        @test @allocated(lhl_ldivH!(xc2, shc, wr)) == 0
        @test @allocated(lhl_refineH!(xc2, Wc2, bc2, shc, wr, 1)) == 0
    end
end

# The explicit-vector trailing update (unit-stride Float32/Float64) must give the same
# reduction as the generic paired sweep, which a row-strided view dispatches to.
# Float32 results from the two differ by summation order alone, and at n ≈ 250 that is
# already ~n·eps in the factors, so each is compared to a Float64 reference instead: the
# explicit kernel must be as accurate as the generic one (within a factor 4 plus roundoff —
# a wrong loop bound, lane mask or dropped term shows up as O(1)).
wilkinson(n) = [i == j ? 1.0 : (j == n ? 1.0 : (i > j ? -1.0 : 0.0)) for i in 1:n, j in 1:n]
relerr(a, b) = norm(a - b) / norm(b)
function reduce_unblocked(J::AbstractMatrix{T}, generic::Bool) where {T}
    n = size(J, 1)
    ipiv = zeros(Int, max(n - 2, 0))
    generic || return LHLFactorization._lhl_reduce_unblocked!(copy(J), ipiv), ipiv
    P = zeros(T, 2n, n)
    P[1:2:(2n), :] .= J
    LHLFactorization._lhl_reduce_unblocked!(view(P, 1:2:(2n), 1:n), ipiv)
    return P[1:2:(2n), :], ipiv
end
@testset "explicit-vector trailing update agrees with the generic one: $T" for T in (Float64, Float32)
    for n in vcat(1:40, [64, 100, 127, 128, 129, 200, 257, 300])
        J = T.(randn(StableRNG(n), n, n))
        Ar, ipr = reduce_unblocked(Float64.(J), true)
        Ag, ipg = reduce_unblocked(J, true)
        Ae, ipe = reduce_unblocked(J, false)
        floor = 100n * eps(T)   # summation-order noise: O(n·eps) with a modest growth constant
        @test ipg == ipe == ipr
        @test relerr(Ae, Ar) <= 4 * relerr(Ag, Ar) + floor
        @test all(abs.(tril(Ae, -2)) .<= 1)
    end
    for J in (
            wilkinson(40), Matrix(1.0I, 30, 30), [1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 9.0],
            triu(randn(StableRNG(9), 50, 50), 1), Float64.(rand(StableRNG(9), -1:1, 150, 150)),
        )
        Ag, ipg = reduce_unblocked(T.(J), true)
        Ae, ipe = reduce_unblocked(T.(J), false)
        @test ipg == ipe
        @test Ag ≈ Ae
    end
end

# The fully complex workspace: the interleaved real-view kernels (trailing update,
# expanded GEMM, grouped GEMV) against the generic paths (reached through a row-strided
# view) and against `\`, the planar solve sweeps, and the |re| + |im| pivot magnitudes.
@testset "fully complex workspace: $T" for T in (ComplexF64, ComplexF32)
    Tr = real(T)
    rtol = Tr === Float32 ? 1.0e-3 : 1.0e-9
    # explicit trailing update vs the generic paired sweep: identical pivots, same values
    # up to summation order.  Past n ≈ 200 the Float32 orders differ by ~n·eps, enough to
    # flip a near-tie |re| + |im| pivot (observed on 1.12 at n = 257), after which the two
    # equally valid reductions diverge — larger sizes are covered by the solve tests below.
    for n in vcat(1:24, Tr === Float32 ? [40, 64, 100, 129] : [40, 64, 100, 129, 200, 257])
        J = T.(complex_randn(StableRNG(n), ComplexF64, n, n))
        Ag, ipg = reduce_unblocked(J, true)
        Ae, ipe = reduce_unblocked(J, false)
        @test ipg == ipe
        @test relerr(Ae, Ag) <= 200n * eps(Tr)
        @test all(abs.(tril(Ae, -2)) .<= sqrt(2) + 4 * eps(Tr))
    end
    # exact ties in |re| + |im| hit the pivot comparison and both interchange branches
    for m in (30, 150)
        J = T.(
            rand(StableRNG(m), -1:1, m, m) .+
                im .* rand(StableRNG(m + 1), -1:1, m, m)
        )
        Ag, ipg = reduce_unblocked(J, true)
        Ae, ipe = reduce_unblocked(J, false)
        @test ipg == ipe
        @test Ag ≈ Ae
        @test all(abs.(tril(Ae, -2)) .<= sqrt(2) + 4 * eps(Tr))
    end
    # Z passes against dense Z, and the documented `factors` layout: Z·H·Z⁻¹ = balanced J
    for n in (17, 80, 200), balance in (true, false)
        J = T.(complex_randn(StableRNG(n), ComplexF64, n, n))
        ws = lhl(J; balance)
        Z = Matrix{T}(I, n, n)
        Zi = Matrix{T}(I, n, n)
        for j in 1:n
            applyZ!(view(Z, :, j), ws)
            applyZinv!(view(Zi, :, j), ws)
        end
        @test Z * Zi ≈ I atol = (Tr === Float32 ? 1.0e-3 : 1.0e-8)
        H = triu(ws.factors, -1)
        @test Z * H * Zi ≈ J rtol = (Tr === Float32 ? 2.0e-3 : 1.0e-8)
    end
    # solves across the unblocked/blocked and sweep-tiling thresholds vs `\`; 530 (x86-64)
    # and 1040 take the ComplexF64 blocked path, 1040 also the x86-64 untiled planar sweeps
    for n in (2, 3, 5, 16, 40, 129, 260, 530, 1040), balance in (true, false)
        Tr === Float32 && n > 530 && continue   # κ·eps already caps Float32 accuracy
        J = T.(complex_randn(StableRNG(n), ComplexF64, n, n))
        b = T.(complex_randn(StableRNG(n + 7), ComplexF64, n))
        ws = lhl(J; balance)
        for (σ, τ) in ((one(T), T(-1 // 20, 3 // 10)), (T(2, -1), T(0, 1)), (one(T), T(-1 // 20)))
            Wm = σ * I + τ * J
            lhl_shift!(ws, σ, τ)
            x = lhl_ldiv!(copy(b), ws)
            @test x ≈ Matrix(Wm) \ b rtol = (n <= 260 ? rtol : 50 * rtol)
            # the raw solve's backward error carries κ(Z), which grows with n
            @test bwd(Matrix(Wm), x, b) < max(800, 2n) * eps(Tr)
        end
    end
    # a second complex shift held against one complex reduction, and refinement
    n = 70
    J = T.(complex_randn(StableRNG(70), ComplexF64, n, n))
    b = T.(complex_randn(StableRNG(71), ComplexF64, n))
    ws = lhl(J)
    sh = LHLShift{T}(ws)
    @test sh isa LHLShift{T, Tr}
    for (γ1, γ2) in ((T(1 // 10, 1 // 5), T(1 // 20, -3 // 10)),)
        lhl_shift!(ws, one(T), -γ1)
        lhl_shift!(sh, ws, one(T), -γ2)
        W1 = Matrix(I - γ1 * J)
        W2 = Matrix(I - γ2 * J)
        @test lhl_ldiv!(copy(b), ws) ≈ W1 \ b rtol = rtol
        @test lhl_ldiv!(copy(b), sh, ws) ≈ W2 \ b rtol = rtol
        x = lhl_refine!(lhl_ldiv!(copy(b), sh, ws), W2, b, sh, ws, 1)
        @test bwd(W2, x, b) < 50 * eps(Tr)
        @test sh.info == 0 && sh.τ == -γ2
    end
    # near-nilpotent: κ(Z) enormous, refinement restores the backward error
    J = T.(triu(complex_randn(StableRNG(72), ComplexF64, 60, 60), 1))
    J[60, 1] = T(1.0e-6)
    b60 = T.(complex_randn(StableRNG(73), ComplexF64, 60))
    Wm = Matrix(I - T(1 // 2) * J)
    ws = lhl(J)
    lhl_shift!(ws, 1, -T(1 // 2))
    x = lhl_refine!(lhl_ldiv!(copy(b60), ws), Wm, b60, ws, 1)
    @test bwd(Wm, x, b60) < 50 * eps(Tr)
    # a singular complex shift is reported, not thrown
    wd = lhl(T[1 0; 0 2])
    lhl_shift!(wd, 1, -1)
    @test wd.info != 0
end

@testset "complex allocation-free paths" begin
    # the second size crosses the blocked threshold (530 for ComplexF64 on x86-64)
    for T in (ComplexF64, ComplexF32), m in (64, max(530, LHLFactorization._lhl_block_min(T) + 18))
        Jm = complex_randn(StableRNG(m), T, m, m) + 3m * I
        ws = lhl(Jm; thread = Val(false))
        sh = LHLShift{T}(ws)
        σm = complex_randn(StableRNG(m + 1), T)
        τm = complex_randn(StableRNG(m + 2), T)
        Wc = Matrix(σm * I + τm * Jm)
        x = complex_randn(StableRNG(m + 3), T, m)
        bc = copy(x)
        lhl_shift!(ws, σm, τm)
        lhl_shift!(sh, ws, σm, τm)
        lhl_ldiv!(x, ws)
        lhl_ldiv!(x, sh, ws)
        applyZ!(x, ws)
        applyZinv!(x, ws)
        lhl_refine!(x, Wc, bc, ws, 1)
        lhl!(ws, Jm; thread = Val(false))
        @test @allocated(lhl_shift!(ws, σm, τm)) == 0
        @test @allocated(lhl_shift!(sh, ws, σm, τm)) == 0
        @test @allocated(lhl_ldiv!(x, ws)) == 0
        @test @allocated(lhl_ldiv!(x, sh, ws)) == 0
        @test @allocated(applyZ!(x, ws)) == 0
        @test @allocated(applyZinv!(x, ws)) == 0
        @test @allocated(lhl_refine!(x, Wc, bc, ws, 1)) == 0
        @test @allocated(lhl!(ws, Jm; thread = Val(false))) == 0
    end
end

# The sizes in "reduction reconstructs J" are fixed, so on a machine whose `_lhl_block_min`
# is above them (any Zen 4: 1280 for Float64, 1920 for Float32) the real-type blocked path
# is never entered by that testset — the complex ones are covered, at line ~763, because
# they size themselves off `_lhl_block_min`.  Cover the real types the same way.
@testset "blocked and unblocked reduction agree, whatever this machine's crossover" begin
    for T in (Float64, Float32)
        nb = LHLFactorization._lhl_block_min(T)
        @test nb < 4096                          # a typo here would make the test vacuous
        for (n, path) in ((64, :unblocked), (nb + 8, :blocked))
            J = randn(StableRNG(n), T, n, n) + T(sqrt(n)) * Matrix{T}(I, n, n)
            ws = lhl(J; thread = Val(false))
            b = randn(StableRNG(7), T, n)
            γ = T(0.01)
            lhl_shift!(ws, one(T), -γ)
            x = lhl_ldiv!(copy(b), ws)
            W = I - γ * J
            @test bwd(W, x, b) < max(800, 2n) * eps(T)
            @test all(abs.(tril(ws.factors, -2)) .<= 1)   # pivoting held on this path
        end
    end
end
