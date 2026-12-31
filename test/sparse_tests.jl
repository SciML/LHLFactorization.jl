# Sparse LHL — the `LHLFactorizationSparseExt` extension (SparseArrays + PureKLU).  Solves
# the shifted family `(σI + τJ)x = b` for a sparse `J` through the package verbs `lhl`,
# `lhl_shift!`, `lhl_ldiv!`, `lhl_refine!`, `lhl!`.
using LHLFactorization, SparseArrays, PureKLU, LinearAlgebra, StableRNGs, Test
using Random: shuffle

include("fixtures/complex.jl")

@test Base.get_extension(LHLFactorization, :LHLFactorizationSparseExt) !== nothing

# a block upper triangular matrix with irreducible diagonal blocks of the given sizes,
# symmetrically permuted at random (so the solver must recover the block structure)
function btf_matrix(sizes; cpl = 0.05, density = 0.5, T = Float64, rng = StableRNG(20260822))
    n = sum(sizes)
    I_ = Int[]
    J_ = Int[]
    V = T[]
    off = 0
    for b in sizes
        if b == 1
            push!(I_, off + 1)
            push!(J_, off + 1)
            push!(V, randn(rng, T))
        else
            for j in 1:b, i in 1:b
                (i == j || rand(rng) < density) || continue
                push!(I_, off + i)
                push!(J_, off + j)
                push!(V, randn(rng, T))
            end
            for i in 1:(b - 1)
                push!(I_, off + i + 1)
                push!(J_, off + i)
                push!(V, randn(rng, T))
            end
            push!(I_, off + 1)
            push!(J_, off + b)
            push!(V, randn(rng, T))
        end
        if off > 0
            for _ in 1:max(1, round(Int, cpl * off * b))
                push!(I_, rand(rng, 1:off))
                push!(J_, off + rand(rng, 1:b))
                push!(V, randn(rng, T))
            end
        end
        off += b
    end
    J = sparse(I_, J_, V, n, n)
    p = shuffle(rng, 1:n)
    return J[p, p]
end

bwd(A, x, b) = norm(A * x - b) / (opnorm(A, 1) * norm(x) + norm(b))

function check(J, F; shifts = ((1.0, -0.1), (1.0, -0.02), (0.3, 1.0), (2.0, 0.5)), tol = 1.0e-10)
    n = size(J, 1)
    TT = eltype(J)
    rng = StableRNG(14)
    for (σ, τ) in shifts
        lhl_shift!(F, σ, τ)
        @test F.info == 0
        b = randn(rng, TT, n)
        x = F \ b
        A = σ * I + τ * J
        @test bwd(A, x, b) < tol
        y = similar(b)
        ldiv!(y, F, b)
        @test y == x
        x2 = copy(x)
        lhl_refine!(x2, A, b, F, 1)
        @test bwd(A, x2, b) < tol
    end
    return
end

@testset "every kernel, mixed block structure, dispatched through `lhl`" begin
    J = btf_matrix([1, 1, 1, 3, 5, 2, 8, 30, 1, 60, 4, 1, 100, 7, 20])
    for kernel in (:lhl, :lu, :auto), small_max in (48, 4, 1000)
        F = lhl(J; kernel, small_max, lu_min = 20)
        @test F isa LinearAlgebra.Factorization
        check(J, F)
        @test sprint(show, MIME"text/plain"(), F) isa String
    end
end

@testset "one irreducible block (2D grid), small and large paths" begin
    N = 12
    L1 = spdiagm(0 => fill(-2.0, N), 1 => ones(N - 1), -1 => ones(N - 1))
    perturbation = spdiagm(
        7 => [0.05 * (mod(i, 7) - 3) for i in 1:(N^2 - 7)],
        -43 => [0.05 * (mod(i, 11) - 5) for i in 1:(N^2 - 43)],
    )
    J = kron(I(N), L1) + kron(L1, I(N)) + perturbation
    for kernel in (:lhl, :lu, :auto), small_max in (48, 200)
        F = lhl(J; kernel, small_max)
        check(J, F)
    end
end

@testset "matrix right-hand sides and a complex right-hand side" begin
    rng = StableRNG(15)
    J = btf_matrix([1, 3, 5, 30, 60, 4, 20])
    n = size(J, 1)
    F = lhl(J; kernel = :auto, lu_min = 20)
    lhl_shift!(F, 1.0, -0.1)
    A = I - 0.1J
    B = randn(rng, n, 5)
    X = F \ B
    @test X isa Matrix{Float64}
    for j in 1:5
        @test bwd(A, X[:, j], B[:, j]) < 1.0e-10
        @test X[:, j] ≈ (F \ B[:, j])
    end
    bc = complex_randn(rng, ComplexF64, n)      # complex RHS on a real factorization, by channels
    xc = F \ bc
    @test bwd(A, xc, bc) < 1.0e-10
end

@testset "complex shifts on a real reduction" begin
    rng = StableRNG(16)
    J = btf_matrix([1, 3, 5, 30, 60, 20])
    n = size(J, 1)
    for kernel in (:lhl, :lu, :auto)
        F = lhl(J; kernel, shift = ComplexF64, lu_min = 20)
        for (σ, τ) in ((1.0 + 0.5im, -0.1), (0.5im, 1.0))
            lhl_shift!(F, σ, τ)
            b = complex_randn(rng, ComplexF64, n)
            x = F \ b
            @test bwd(σ * I + τ * J, x, b) < 1.0e-10
        end
    end
end

@testset "re-reduce with new values, and singular shift reported not thrown" begin
    J = btf_matrix([3, 5, 1, 20, 60, 1, 1, 12])
    F = lhl(J; kernel = :auto)
    J2 = copy(J)
    J2.nzval .= randn(StableRNG(17), nnz(J2))
    lhl!(F, J2)
    check(J2, F)
    # a structurally singular matrix: info reports it, no throw
    Jz = copy(J)
    Jz[:, 1] .= 0
    dropzeros!(Jz)
    Fz = lhl(Jz; kernel = :lhl)
    lhl_shift!(Fz, 0.0, 1.0)
    @test Fz.info != 0
    @test !LinearAlgebra.issuccess(Fz)
end

@testset "threaded shift/reduce is bit-identical to serial" begin
    rng = StableRNG(18)
    J = btf_matrix([1, 40, 3, 80, 1, 60, 100])
    n = size(J, 1)
    for kernel in (:lhl, :lu, :auto)
        Fs = lhl(J; kernel, lu_min = 20, thread = false)
        Ft = lhl(J; kernel, lu_min = 20, thread = true)
        @test Ft.vstore == Fs.vstore
        for (σ, τ) in ((1.0, -0.1), (0.3, 1.0))
            lhl_shift!(Fs, σ, τ)
            lhl_shift!(Ft, σ, τ)
            @test Ft.gstore == Fs.gstore
            @test Ft.info == Fs.info
            b = randn(rng, n)
            @test (Ft \ b) == (Fs \ b)
        end
    end
end

@testset "consumer hook: lhl_isreduced" begin
    J = btf_matrix([1, 3, 5, 30, 4])       # reducible: several blocks
    F = lhl(J)
    @test lhl_isreduced(F)
    lhl_shift!(F, 2.0, -0.1)
    @test !lhl_chain_active(F)
    dense = lhl(Matrix(J))
    lhl_shift!(dense, 2.0, -0.1)
    @test !lhl_chain_active(dense)
end

@testset "Int32 indices and Float32" begin
    J = btf_matrix([1, 3, 5, 20, 1, 40])
    F = lhl(SparseMatrixCSC{Float64, Int32}(J); kernel = :auto, lu_min = 10)
    check(J, F)
    Jf = btf_matrix([3, 5, 1, 20, 40]; T = Float32)
    check(Jf, lhl(Jf; kernel = :lhl); tol = 1.0e-4)
end

# Omit the local diagonal so the CSC map also handles inserted shift entries.
function chain_matrix(m, q = 3)
    rng = StableRNG(32)
    J = spzeros(2q * m, 2q * m)
    for i in 0:(m - 1), r in 1:q
        k = 2q * i + r
        J[k, k + q] = 1.0
        for j in max(0, i - 1):min(m - 1, i + 1), c in 1:(2q)
            J[k + q, 2q * j + c] = 0.02 * randn(rng) - (i == j && c == r)
        end
    end
    return J
end

@testset "paired block widths and orderings" begin
    m = 17
    for q in 1:8
        J = chain_matrix(m, q)
        p = vec(permutedims(reshape(1:size(J, 1), 2q, m)))
        B = randn(StableRNG(q), size(J, 1), 2)
        for A in (J, SparseMatrixCSC{Float64, Int32}(J[p, p]))
            F = lhl(A; lhl_max = 24)
            for σ in (-10.0, 0.0, 3.0)
                lhl_shift!(F, σ, 1.0)
                @test lhl_chain_active(F) == !iszero(σ)
                @test (σ * I + A) * (F \ B) ≈ B
                x = view(zeros(2 * size(A, 1)), 1:2:(2 * size(A, 1)))
                ldiv!(x, F, B[:, 1])
                @test (σ * I + A) * x ≈ B[:, 1]
            end
        end
    end
    @test isnothing(lhl(chain_matrix(m, 9); lhl_max = 24).chain)
end

@testset "small chains retain the dense cost comparison" begin
    J = chain_matrix(2, 8)
    F = lhl(J; shift = ComplexF64)
    @test F.sym.nlu == 0 && isnothing(F.sym.chain)
    σ = 2.0 + 0.001im
    lhl_shift!(F, σ, 1.0)
    b = complex.(sin.(1.0:32))
    @test (σ * I + J) * (F \ b) ≈ b
    @test lhl(J; kernel = :lu).sym.nlu == 1
end

@testset "cyclic chain fallback checks the first solution" begin
    n = 16
    E = sparse(1.0I, n, n)
    C = E[:, circshift(1:n, 1)]
    J = [-E E; C (C - 2E)]
    W = 1.04I + J
    b = sin.(1.0:2n)
    for opts in ((;), (; lhl_max = 24), (; kernel = :lu))
        F = lhl(J; opts...)
        lhl_shift!(F, 1.04, 1.0)
        @test issuccess(F)
        @test norm(W * (F \ b) - b) / norm(b) < 1.0e-10
        @test W * (F \ [b 2b]) ≈ [b 2b]
    end
end

@testset "check each shift after a strict pivot retry" for (n, entry, shifts) in (
            (24, 0.1, (1.55, 3.8)), (22, 0.5, (1.48, 2.5, 1.368)),
            (24, 0.1, (1.55, 2.5, 1.45)),
        ), preallocate in (nothing, true)
    E = sparse(1.0I, n, n)
    C = E[:, circshift(1:n, 1)]
    J = [-E E; C (C - 2E)]
    J[1, 2] = entry
    F = lhl(J; lu_fully_preallocated = preallocate)
    b = sin.(1.0:2n)
    B = [b 2b]
    for σ in shifts
        lhl_shift!(F, σ, 1.0)
        @test issuccess(F)
        W = σ * I + J
        x = F \ b
        @test bwd(W, x, b) < 1.0e-10
        @test norm(W * x - b) / norm(b) < 1.0e-10
        @test norm(W * (F \ B) - B) / norm(B) < 1.0e-10
    end
end

@testset "large lower multipliers despite moderate reciprocal growth" begin
    n = 12
    H = diagm(1 => ones(n - 1))
    H[1, 1] = H[2, 2] = 2.0^(-30)
    H[3:n, 1] = 64.0 .^ ((3:n) .- n)
    J = sparse(ones(n, n))
    nonzeros(J) .= vec(H)
    F = lhl(J; kernel = :lu)
    b = sin.(1.0:n)
    for σ in (10.0, 0.0)
        lhl_shift!(F, σ, 1.0)
        @test issuccess(F)
        @test norm((σ * I + J) * (F \ b) - b) / norm(b) < 1.0e-10
    end
end

@testset "weakly linked paired chains skip block tridiagonal elimination" begin
    # Eight bound and mobile species per cell. Only one species diffuses.
    m = 17
    J = spzeros(16m, 16m)
    for i in 0:(m - 1), r in 1:8
        k = 16i + r
        J[k, k] = -1.0
        J[k + 8, k + 8] = -4.0
        J[k, k + 8] = J[k + 8, k] = 1.0
        r > 1 && (J[k + 8, k + 7] = J[k + 7, k + 8] = 0.2)
        i > 0 && r == 1 && (J[k + 8, k - 8] = J[k - 8, k + 8] = 0.1)
    end
    p = vec(permutedims(reshape(1:(16m), 16, m)))
    for A in (J, J[p, p]), cutoff in (24, 4096)
        F = lhl(A; lhl_max = cutoff)
        @test isnothing(F.chain)
        @test F.sym.nlu == 1
        @test !isnothing(only(F.schur))
        lhl_shift!(F, 0.81, -0.1)
        @test only(F.schur).active
        check(A, F; shifts = ((0.81, -0.1), (0.82, -0.1)))
    end
    # A shift can nearly cancel a local pivot even on a well-conditioned
    # matrix. Reject the reused pivots before solving the current system.
    b = sin.(1.0:(16m))
    for kernel in (:auto, :lu), σ in (nextfloat(1.0), 1.0000000001)
        F = lhl(J; kernel)
        for shift in (3.0, σ)
            lhl_shift!(F, shift, 1.0)
            A = shift * I + J
            @test issuccess(F)
            @test bwd(A, F \ b, b) < 1.0e-10
            @test A * (F \ [b 2b]) ≈ [b 2b]
        end
    end
    # Diagonal neighbor blocks from diffusion of all eight species.
    for i in 1:(m - 1), r in 2:8
        k = 16i + r
        J[k + 8, k - 8] = J[k - 8, k + 8] = 0.1
    end
    for A in (J, J[p, p])
        F = lhl(A; lhl_max = 24)
        lhl_shift!(F, 0.81, -0.1)
        @test lhl_chain_active(F)
    end
end

@testset "pivoting inside a reduced block" begin
    J = chain_matrix(17, 2)
    fill!(nonzeros(J), 0.0)
    J[3, 3] = -1.0
    J[3, 4] = J[4, 3] = 1.0
    b = collect(1.0:size(J, 1))
    F = lhl(J; lhl_max = 24)
    lhl_shift!(F, 1.0, 1.0)
    @test lhl_chain_active(F)
    @test (I + J) * (F \ b) ≈ b

    # Moving the pivot to the next cell requires a global LU pivot.
    J[3, 4] = J[4, 3] = 0.0
    J[3, 7] = J[7, 3] = 1.0
    lhl!(F, J)
    lhl_shift!(F, 1.0, 1.0)
    @test !lhl_chain_active(F) && issuccess(F)
    @test (I + J) * (F \ b) ≈ b
end

@testset "block-tridiagonal mechanical chains" begin
    m = 24
    J = chain_matrix(m)
    p = vec(permutedims(reshape(1:(6m), 6, m)))
    B = randn(StableRNG(19), 6m, 3)
    b = complex.(B[:, 1], B[:, 2])
    E = Base.get_extension(LHLFactorization, :LHLFactorizationSparseExt)
    for A in (J, SparseMatrixCSC{Float64, Int32}(J[p, p]))
        F = lhl(A; lhl_max = 24)
        @test F.chain !== nothing
        @test !lhl_chain_active(F)
        check(A, F; shifts = ((-20.0, 1.0), (2.0, -0.1), (2.0, 0.0)))
        @test lhl_chain_active(F)
        lhl_shift!(F, 2.0, -0.1)
        W = 2I - 0.1A
        @test W * (F \ B) ≈ B
        @test W * (F \ b) ≈ b
        G = E.SparseLHLFactorization(F)
        lhl_shift!(G, -1.0, 0.2)
        @test lhl_chain_active(G) && G.chain !== F.chain
        @test (0.2A - I) * (G \ B) ≈ B
        @test W * (F \ B) ≈ B
        H = E.SparseLHLFactorization(F; shift = ComplexF64)
        lhl_shift!(H, 2.0im, 1.0)
        @test H.chain === nothing
        @test !lhl_chain_active(H)
        @test (2.0im * I + A) * (H \ b) ≈ b

        # A zero position pivot needs pivoting even though A is invertible.
        for σ in (0.0, 1.0e-14)
            lhl_shift!(F, σ, 1.0)
            @test !lhl_chain_active(F) && issuccess(F)
            @test (σ * I + A) * (F \ B) ≈ B
        end
        lhl_shift!(F, 1.0e110, 1.0e109)
        @test lhl_chain_active(F)
        @test (1.0e110 * I + 1.0e109A) * (F \ B) ≈ B

        Z = copy(A)
        fill!(nonzeros(Z), 0.0)
        lhl!(F, Z)
        @test !lhl_chain_active(F)
        # G shares the reduction, but its shift still belongs to the old values.
        @test !lhl_chain_active(G)
        @test_throws ArgumentError lhl_shift!(G, im, 1.0)
        @test !lhl_chain_active(G)
        lhl_shift!(G, 1.0, 1.0)
        @test lhl_chain_active(G)
        @test G \ B ≈ B
        lhl_shift!(F, 0.0, 1.0)
        @test !issuccess(F) && !lhl_chain_active(F)
        lhl!(F, A)
        lhl_shift!(F, 2.0, -0.1)
        @test lhl_chain_active(F)
        @test W * (F \ B) ≈ B
    end
    # The first reduced velocity block is singular, but it couples to its
    # neighbor. The next update uses the same pattern and safe pivots.
    A = copy(J)
    fill!(nonzeros(A), 0.0)
    for k in 1:3
        A[k, k + 3] = A[k + 3, k] = 1.0
        A[k + 3, k + 9] = A[k + 9, k + 3] = 1.0
    end
    F = lhl(A; lhl_max = 24)
    lhl_shift!(F, 1.0, 1.0)
    @test !lhl_chain_active(F) && issuccess(F)
    @test (I + A) * (F \ B) ≈ B
    lhl!(F, J)
    lhl_shift!(F, 1.0, 1.0)
    @test lhl_chain_active(F)
    @test (I + J) * (F \ B) ≈ B
    @test lhl(J; kernel = :lu).chain === nothing
    @test lhl(Float32.(J); lhl_max = 24).chain === nothing
    for (r, c) in ((4, 6m), (1, 5))
        A = copy(J)
        A[r, c] = 1.0
        @test lhl(A; lhl_max = 24).chain === nothing
    end
end

@testset "chain pivot accuracy and strided fallback" begin
    # The first reduced block is nearly rank one. Coupling to the second
    # node keeps the complete system well conditioned.
    J = chain_matrix(24)
    nonzeros(J) .*= 1.0e-8
    for i in 1:6:144, j in 0:2
        J[i + j, i + j + 3] = 1.0
    end
    for k in 1:3
        J[k + 3, k + 9] = J[k + 9, k + 3] = 1.0
        for j in 1:3
            J[k + 3, j + 3] = j == k ? 5.0e-6 : 1.0
        end
    end
    A = I + J
    b = zeros(144)
    b[4:6] .= (1.0, 2.0, 3.0)
    F = lhl(J)
    lhl_shift!(F, 1.0, 1.0)
    @test issuccess(F) && !lhl_chain_active(F)
    @test bwd(A, F \ b, b) < 1.0e-10
    @test A * (F \ [b 2b]) ≈ [b 2b]
    J = chain_matrix(24)
    lhl!(F, J)
    data = ones(288)
    x = view(data, 1:2:288)
    for σ in (2.0, 0.0, 2.0)
        lhl_shift!(F, σ, 1.0)
        @test lhl_chain_active(F) == !iszero(σ)
        lhl_ldiv!(copyto!(x, b), F)
        @test bwd(σ * I + J, x, b) < 1.0e-10
        @test all(isone, data[2:2:end])
    end
end

@testset "chain growth across both back substitutions" begin
    J = chain_matrix(24)
    nonzeros(J) .*= 1.0e-8
    for i in 1:6:144, k in 0:2
        J[i + k, i + k + 3] = 1.0
        J[i + k + 3, i + k + 3] = 1.0
        neighbor = i == 1 ? 6 : i == 7 ? -6 : 0
        J[i + k + 3, i + k + neighbor] = 1.0
    end
    b = sin.(1.0:144)
    F = lhl(J)
    for σ in (1.0e-5, 2.0)
        A = σ * I + J
        lhl_shift!(F, σ, 1.0)
        @test issuccess(F) && lhl_chain_active(F) == (σ == 2.0)
        @test bwd(A, F \ b, b) < 1.0e-10
        @test A * (F \ [b 2b]) ≈ [b 2b]
    end
end

@testset "chain fallbacks choose fresh pivots" begin
    J = chain_matrix(24)
    for j in 4:6:144, k in 0:2, i in max(4, j - 6):6:min(142, j + 6), l in 0:2
        J[i + l, j + k] = 0.0
    end
    J = J - I
    F = lhl(J)
    b = sin.(1.0:144)
    # A shift too small for block elimination can still be well conditioned.
    # Check the first solution after each shift, before a retry can repair it.
    for σ in (1.0, 3.0, 1.002, 1.0000000001)
        lhl_shift!(F, σ, 1.0)
        A = σ * I + J
        @test issuccess(F)
        @test bwd(A, F \ b, b) < 1.0e-10
        @test A * (F \ [b 2b]) ≈ [b 2b]
    end
end

@testset "sparse elimination of paired variables" begin
    # Positions and velocities on a grid. The two lower blocks have
    # different patterns, and the position diagonal is implicit.
    m = 12
    n = m^2
    D = spdiagm(-1 => ones(m - 1), 0 => fill(-2.0, m), 1 => ones(m - 1))
    E = sparse(1.0I, m, m)
    H, V = kron(E, D), kron(D, E)
    Z = spzeros(n, n)
    Q = spdiagm(0 => collect(range(0.5, 1.0; length = n)))
    J = [Z Q; (H - I) (V - I)]
    rng = StableRNG(118)
    p = shuffle(rng, 1:2n)
    B = randn(rng, 2n, 3)
    b = complex.(B[:, 1], B[:, 2])
    ext = Base.get_extension(LHLFactorization, :LHLFactorizationSparseExt)
    for A in (J, SparseMatrixCSC{Float64, Int32}(J[p, p]))
        F = lhl(A; lhl_max = 24)
        @test only(F.schur) !== nothing && isnothing(F.chain)
        @test length(F.schur[1].values) == nnz(H + V)
        check(A, F; shifts = ((2.0, -0.1), (3.0, -0.1), (1.0, 0.0)))
        @test !isassigned(F.lu, 1)
        G = ext.SparseLHLFactorization(F; shift = ComplexF64)
        @test G.schur[1].direct.plan === F.schur[1].direct.plan
        @test G.schur[1].direct !== F.schur[1].direct
        lhl_shift!(G, 1 + 2im, -0.2im)
        @test G.schur[1].active && !lhl_chain_active(G)
        @test ((1 + 2im) * I - 0.2im * A) * (G \ B) ≈ B
        # The unshifted matrix is invertible but has zero local pivots.
        for (σ, active) in ((2.0, true), (0.0, false), (1.0e-14, false), (3.0, true))
            lhl_shift!(F, σ, 1.0)
            W = σ * I + A
            @test issuccess(F) && F.schur[1].active == active
            @test !lhl_chain_active(F)
            @test W * (F \ B) ≈ B
            @test W * (F \ b) ≈ b
            dest = view(zeros(4n), 1:2:4n)
            ldiv!(dest, F, B[:, 1])
            @test W * dest ≈ B[:, 1]
        end
        @test isassigned(F.lu, 1)
        # Reuse the symbolic plan across a shared numeric refresh.
        A2 = copy(A)
        nonzeros(A2) .*= 0.5
        lhl!(G, A2)
        @test !G.schur[1].active
        lhl_shift!(F, 2.0, -1.0)
        @test F.schur[1].active
        @test (2I - A2) * (F \ b) ≈ b
        lhl_shift!(G, 2.0im, 1.0)
        @test (2im * I + A2) * (G \ B) ≈ B
        lhl_shift!(F, 0.0, 0.0)
        @test !issuccess(F) && !F.schur[1].active
        @test all(isnothing, lhl(A; kernel = :lu).schur)
    end
    # Make the reduced matrix exactly singular at a nonzero shift while
    # retaining the full grid pattern. The next shift can still recover.
    A = copy(J)
    nonzeros(A) .= 0
    for a in (1.0, 49.0)
        for i in 1:n
            A[i, n + i] = A[n + i, i] = a
        end
        F = lhl(A; lhl_max = 24)
        lhl_shift!(F, a, 1.0)
        @test !F.schur[1].active && !issuccess(F)
        lhl_shift!(F, 2a, 1.0)
        @test F.schur[1].active && issuccess(F)
        @test (2a * I + A) * (F \ B) ≈ B
    end
    # Symbolic selection must work before the integrator fills in J.
    proto = copy(J)
    fill!(nonzeros(proto), 0.0)
    F = lhl(proto)
    @test only(F.schur) !== nothing
    lhl!(F, J)
    lhl_shift!(F, 2.0, -0.5)
    @test F.schur[1].active && (2I - 0.5J) * (F \ B) ≈ B

    # Nonuniform local diagonals and shifts that cancel just one pivot.
    J[1, 1] = -1.0
    F = lhl(J; lu_fully_preallocated = true)
    @test isassigned(F.lu, 1)
    for (σ, active) in ((3.0, true), (nextfloat(1.0), false), (2.0, true))
        lhl_shift!(F, σ, 1.0)
        @test F.schur[1].active == active
        @test (σ * I + J) * (F \ B) ≈ B
    end

    # q*v would overflow before division by the equally large pivot.
    M = sparse(1.0I, n, n)
    A = [1.0e308M 1.0e308M; -M (M - H - V)]
    F = lhl(A)
    lhl_shift!(F, 0.0, 1.0)
    v = fill(2.0, n)
    @test F.schur[1].active
    @test F \ [zeros(n); (2M - H - V) * v] ≈ [-v; v]

    # Two local rows sharing the same partner do not form diagonal Q.
    P = copy(J)
    P[1, n + 1] = 0.0
    P[1, n + 2] = 1.0
    dropzeros!(P)
    @test all(isnothing, lhl(P; lhl_max = 24).schur)
end

@testset "growth across both stages of sparse elimination" begin
    n = 24
    E = sparse(1.0I, n, n)
    R = E[:, [isodd(i) ? i + 1 : i - 1 for i in 1:n]]
    C = E[:, circshift(1:n, 1)]
    J = [-E E; R 0.01C]
    b = sin.(1.0:2n)
    F = lhl(J)
    for (σ, active) in ((1.01, true), (1.00001, false), (1.01, true))
        lhl_shift!(F, σ, 1.0)
        W = σ * I + J
        @test F.schur[1].active == active
        @test bwd(W, F \ b, b) < 1.0e-10
        @test W * (F \ [b 2b]) ≈ [b 2b]
    end
end

@testset "paired sparse shifts account for the work per RHS" begin
    # Exercise the fill probe and the larger-block path without a probe.
    m = 40
    n = m^2
    P, E = sparse(1.0I, m, m), sparse(1.0I, n, n)
    H = spdiagm(1 => ones(m - 1), -1 => ones(m - 1))
    mesh = kron(P, H) + kron(H, P)
    cycle = E[:, circshift(1:n, 1)]
    chord = copy(cycle)
    chord[1, 4] = 0.5
    proto = copy(chord)
    proto[1, 4] = 0.0
    @test nnz(proto) == nnz(chord) == n + 1
    b = sin.(1.0:2n)
    for lhl_max in (24, 4096)
        for C in (cycle, proto, chord)
            J = [-E E; C (C - 2E)]
            F = lhl(J; lhl_max)
            @test isnothing(only(F.schur))
            lhl_shift!(F, 140.0, 1.0)
            @test bwd(140I + J, F \ b, b) < 1.0e-14
        end
        for (C, use_pencil) in ((cycle + cycle', false), (mesh, true))
            J = [-E E; C (C - 2E)]
            F = lhl(J; lhl_max)
            lhl_shift!(F, 100.0, 1.0)
            @test only(F.schur).active
            @test (only(F.schur).degree > 0) == use_pencil
            @test bwd(100I + J, F \ b, b) < 1.0e-14
        end
    end
    # More solves amortize the direct factorization on the same mesh.
    J = [-E E; mesh (mesh - 2E)]
    F = lhl(J; solves_per_shift = 32)
    lhl_shift!(F, 100.0, 1.0)
    @test only(F.schur).active && only(F.schur).degree < 0
    @test bwd(100I + J, F \ b, b) < 1.0e-14
end

@testset "low fill across stored-link and probe boundaries" begin
    for (n, links, bidirectional, value, σ) in (
            (576, 24, false, 0.0, 500.0), (576, 25, false, 0.0, 500.0),
            (576, 25, false, 0.5, 550.0), (576, 48, false, 0.5, 550.0),
            (2304, 1, true, 0.0, 44.0), (2304, 49, true, 0.5, 44.0),
        )
        E = sparse(1.0I, n, n)
        C = E[:, circshift(1:n, 1)]
        bidirectional && (C = C + C')
        for i in 1:links
            C[i, i + 3] = 0.5
            C[i, i + 3] = value
        end
        @test nnz(C) == (bidirectional ? 2n : n) + links
        J = [-E E; C (C - 2E)]
        b = sin.(1.0:2n)
        F = lhl(J)
        for shift in (σ, σ + 10)
            lhl_shift!(F, shift, 1.0)
            S = only(F.schur)
            @test isnothing(S) || (S.active && S.degree < 0)
            @test bwd(shift * I + J, F \ b, b) < 1.0e-14
        end
    end
end

@testset "quadratic pencil for paired sparse shifts" begin
    # Unequal D and B distinguish column scaling from row scaling.
    m = 24
    n = m^2
    rng = StableRNG(63)
    E = sparse(1.0I, n, n)
    P = sparse(1.0I, m, m)
    H = spdiagm(1 => ones(m - 1), -1 => ones(m - 1))
    C = kron(P, H) + kron(H, P)
    D = spdiagm(0 => rand(rng, n))
    B = spdiagm(0 => 1 .+ rand(rng, n))
    J = [D B; (C - 2E) (C - E)]
    perm = shuffle(rng, 1:2n)
    A = SparseMatrixCSC{Float64, Int32}(J[perm, perm])
    b = randn(rng, 2n, 3)
    F = lhl(A; solves_per_shift = 1)
    ext = Base.get_extension(LHLFactorization, :LHLFactorizationSparseExt)
    G = ext.SparseLHLFactorization(F; shift = ComplexF64)
    @test F.schur[1].pencil === G.schur[1].pencil
    @test F.schur[1].work !== G.schur[1].work
    for σ in (-100.0, -4.0, -100.0)
        lhl_shift!(F, σ, 1.0)
        @test issuccess(F) && F.schur[1].active && !lhl_chain_active(F)
        @test (F.schur[1].degree >= 0) == (σ == -100.0)
        W = σ * I + A
        @test F \ b ≈ W \ b rtol = 1.0e-13
        @test bwd(W, F \ b[:, 1], b[:, 1]) < 1.0e-14
    end
    lhl_shift!(G, 1 + 2im, -0.02im)
    @test G.schur[1].degree > 0
    @test G \ b ≈ ((1 + 2im) * I - 0.02im * A) \ b rtol = 1.0e-13
    @test F \ b ≈ (A - 100I) \ b rtol = 1.0e-13
    @test !isassigned(F.lu, 1) && !isassigned(G.lu, 1)
    # Refresh the shared coefficients via the sibling, keeping the shift.
    nonzeros(A) .*= 0.5
    lhl!(G, A)
    lhl_shift!(F, -100.0, 1.0)
    @test F.schur[1].degree > 0
    @test F \ b ≈ (A - 100I) \ b rtol = 1.0e-13

    # A product R*B can underflow even though the scaled contribution
    # z²*R*B is order one. This shift must use direct elimination.
    A = 1.0e-200 * [spzeros(n, n) E; (C - 2E) (0.0C)]
    F = lhl(A; solves_per_shift = 1)
    lhl_shift!(F, 1.0e-200, 1.0)
    @test F.schur[1].degree < 0 && issuccess(F)
    @test (1.0e-200I + A) * (F \ b) ≈ b
end

@testset "SchurKLU on paired LHL blocks" begin
    n = 13
    E = sparse(1.0I, n, n)
    P = E[:, circshift(1:n, 1)]
    C = P + 0.125P'
    J = [spzeros(n, n) E; C (1.2E - 0.001C)]
    F = lhl(J; lhl_max = 24)
    @test F.schur[1].direct isa PureKLU.SchurKLU
    b = sin.(1.0:2n)
    for σ in (2.0, 0.1)
        lhl_shift!(F, σ, 1.0)
        W = σ * I + J
        @test issuccess(F)
        @test norm(W * (F \ b) - b) / norm(b) < 1.0e-10
        @test W * (F \ [b 2b]) ≈ [b 2b]
    end
    for scale in (0, 2)
        J = [spzeros(n, n) 49E; 49E 0.001 * (E + C)]
        J[n + 1, n + 1] = J[n + 1, n + 2] = J[n + 1, 2n] = 0.0
        F = lhl(J; lu_scale = scale, lhl_max = 24)
        for σ in (49.0, 50.0, 49.0)
            lhl_shift!(F, σ, 1.0)
            if σ == 49.0
                @test !F.schur[1].active && !issuccess(F)
            else
                @test issuccess(F) && (σ * I + J) * (F \ b) ≈ b
            end
        end
    end
end

@testset "paired graphs still compare sparse fill with dense reduction" begin
    n = 512
    E = sparse(1.0I, n, n)
    C = E[:, circshift(1:n, -1)]
    rng = StableRNG(118)
    A = sparse([rand(rng) < 20 / n ? randn(rng) : 0.0 for _ in 1:n, _ in 1:n])
    J = [spzeros(n, n) E; (C - 2E) (0.01A - E)]
    F = lhl(J)
    @test isempty(F.schur) && F.sym.nbig == 1
    lhl_shift!(F, 2.0, -0.5)
    b = sin.(1.0:2n)
    @test (2I - 0.5J) * (F \ b) ≈ b
end

@testset "independent Schur solves in a block triangular system" begin
    n = 24
    E = sparse(1.0I, n, n)
    P = E[:, circshift(1:n, 1)]
    C = P + 0.125P'
    A = [-E E; C (C - 2E)]
    B = [E E; C (C - 2E)]
    J = [A sparse(1.0I, 2n, 2n); spzeros(2n, 2n) B]
    rng = StableRNG(510)
    p = shuffle(rng, 1:4n)
    J = J[p, p]
    b = randn(rng, 4n, 3)
    F = lhl(J; lhl_max = 24)
    @test F.sym.nlu == 2 && all(!isnothing, F.schur)
    @test F.schur[1].direct !== F.schur[2].direct
    for (σ, active) in ((100.0, 2), (1.0, 1), (4.0, 2))
        lhl_shift!(F, σ, 1.0)
        @test issuccess(F) && count(C -> C.active, F.schur) == active
        W = σ * I + J
        @test W * (F \ b) ≈ b
        @test W * (F \ b[:, 1]) ≈ b[:, 1]
    end
end

_shift_bytes(F, σ) = @allocated lhl_shift!(F, σ, one(σ))

@testset "preallocated first shifts and strict pivot retry" begin
    # Consecutive side lengths keep the adjacency nonsingular at σ = 1.
    m = 16
    n = m * (m + 1)
    E = sparse(1.0I, n, n)
    H(d) = spdiagm(1 => ones(d - 1), -1 => ones(d - 1))
    C = kron(sparse(1.0I, m, m), H(m + 1)) + kron(H(m), sparse(1.0I, m + 1, m + 1))
    J = [-E E; C (C - 2E)]
    # Separate blocks are eligible for Schur elimination instead of the chain solver.
    A = blockdiag(J, J)
    b = sin.(1.0:size(A, 1))
    for T in (Float64, ComplexF64), scale in 0:2
        opts = (; shift = T, lu_scale = scale, lu_fully_preallocated = true, lhl_max = 24, solves_per_shift = 1)
        for (s, active, pencil) in ((100.0, true, true), (3.0, true, false), (1.0, false, false))
            σ = T(s)
            _shift_bytes(lhl(A; opts...), σ)
            F = lhl(A; opts...)
            @test _shift_bytes(F, σ) == 0
            @test all(c -> c.active == active, F.schur)
            active && @test all(c -> (c.degree >= 0) == pencil, F.schur)
            @test (σ * I + A) * (F \ b) ≈ b
        end
    end
    n = 24
    E = sparse(1.0I, n, n)
    P = E[:, circshift(1:n, 1)]
    J = [-E E; P (P - 2E)]
    J[1, 2] = 0.1
    _shift_bytes(lhl(J; lu_fully_preallocated = true), 1.55)
    F = lhl(J; lu_fully_preallocated = true)
    @test _shift_bytes(F, 1.55) == 0
    @test only(F.lu).common.tol == 0.001
    @test !only(F.lufactored)
end

@testset "simultaneous lazy Schur fallbacks" begin
    n, blocks = 64, 320
    E = sparse(1.0I, n, n)
    P = E[:, circshift(1:n, 1)]
    C = P + 0.125P'
    J = kron(sparse(1.0I, blocks, blocks), [-E E; C (C - 2E)])
    F = lhl(J; thread = true, lhl_max = 24)
    if Threads.nthreads() > 1
        @test !isempty(F.shift_chunks) && !isempty(F.reduce_chunks)
    end
    ext = Base.get_extension(LHLFactorization, :LHLFactorizationSparseExt)
    G = ext.SparseLHLFactorization(F; shift = ComplexF64)
    A = 0.5J
    A0 = copy(A)
    lhl!(G, A)
    S = lhl(A; lhl_max = 24)
    b = sin.(1.0:size(J, 1))
    original = copy(b)
    @test all(i -> !isassigned(F.lu, i), eachindex(F.lu))
    for (σ, active) in ((0.5, false), (2.0, true))
        lhl_shift!(F, σ, 1.0)
        lhl_shift!(S, σ, 1.0)
        @test issuccess(F) && all(c -> c.active == active, F.schur)
        @test length(unique(objectid, F.lu)) == blocks
        x = F \ b
        @test x == S \ b
        @test (σ * I + A) * x ≈ b
    end
    @test A == A0 && b == original
end
