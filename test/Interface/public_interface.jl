using LHLFactorization, LinearAlgebra, Test

fixture_matrix(n) = [0.125 * (mod(3i * j + 5i + 7j, 17) - 8) for i in 1:n, j in 1:n]

@testset "generic workspace lifecycle" begin
    J = fixture_matrix(5)
    ws = LHLWorkspace{Float64}(5)

    @test lhl_reduce!(ws, view(J, :, :), false) === ws
    @test lhl_shift!(ws, 1.0, -0.1) === ws

    b = [1.0, -2.0, 3.0, 4.0, -5.0]
    expected = Matrix(I - 0.1 * J) \ b
    x = lhl_ldiv!(view(copy(b), :), ws)
    @test x ≈ expected

    x0 = [3.0, 1.0, -2.0, 5.0, -4.0]
    transformed = copy(x0)
    @test applyZ!(transformed, ws) === transformed
    @test applyZinv!(transformed, ws) === transformed
    @test transformed ≈ x0
end

@testset "generic allocating and reusing entry points" begin
    J = fixture_matrix(4)
    ws = lhl(view(J, :, :); balance = false)
    @test ws isa LHLWorkspace

    J2 = fixture_matrix(6)
    @test lhl!(ws, J2; balance = true) === ws
    lhl_shift!(ws, 1.0, 0.2)
    b = collect(1.0:6.0)
    A = Matrix(I + 0.2 * J2)
    x = lhl_ldiv!(copy(b), ws)
    @test x ≈ A \ b
end

@testset "generic iterative refinement" begin
    J = fixture_matrix(7)
    b = collect(1.0:7.0)
    ws = lhl(J)
    A = Matrix(I - 0.05 * J)
    lhl_shift!(ws, 1.0, -0.05)
    x = lhl_ldiv!(copy(b), ws)
    @test lhl_refine!(x, A, b, ws, 1) === x
    @test A * x ≈ b rtol = 1.0e-10
end

@testset "generic complex shifts against a real reduction" begin
    J = fixture_matrix(9)
    b = collect(1.0:9.0)
    τ = -0.05 + 0.02im

    ws = lhl(view(J, :, :); shift = ComplexF64)
    @test ws isa LHLWorkspace{Float64, Float64, ComplexF64}
    lhl_shift!(ws, 1.0, τ)
    z = lhl_ldiv!(ComplexF64.(b), ws)
    @test z ≈ Matrix(I + τ * J) \ b

    # a second, complex shift held alongside the workspace's own real one
    wr = lhl(J)
    sh = LHLShift{ComplexF64}(wr)
    @test sh isa LHLShift{ComplexF64}
    @test lhl_shift!(wr, 1.0, -0.05) === wr
    @test lhl_shift!(sh, wr, 1.0, τ) === sh
    @test lhl_ldiv!(copy(b), wr) ≈ Matrix(I - 0.05 * J) \ b
    zc = lhl_ldiv!(ComplexF64.(b), sh, wr)
    @test zc ≈ Matrix(I + τ * J) \ b
    @test lhl_refine!(zc, Matrix(I + τ * J), ComplexF64.(b), sh, wr, 1) === zc
    @test Matrix(I + τ * J) * zc ≈ b rtol = 1.0e-10

    @test LHLShift{ComplexF64}(9) isa LHLShift{ComplexF64}
    @test_throws ArgumentError LHLWorkspace{Float64}(9; shift = ComplexF32)
end

@testset "generic thread keyword and shift-field forwarding" begin
    J = fixture_matrix(11)
    for thread in (Val(true), Val(false), true, false)
        ws = LHLWorkspace{Float64}(11)
        @test lhl_reduce!(ws, J, true, thread) === ws
        @test lhl!(ws, J; thread) === ws
        @test lhl(J; thread) isa LHLWorkspace
    end

    ws = lhl(J)
    lhl_shift!(ws, 1.0, -0.25)
    # the shift-dependent fields are reachable through the workspace as well
    for name in (:Gt, :rdiag, :swap, :resid, :σ, :τ, :info)
        @test name in propertynames(ws)
        @test getproperty(ws, name) === getproperty(ws.shift, name)
    end
    @test ws.info == 0
end

@testset "generic adjoint solves and transformations" begin
    J = fixture_matrix(8)
    b = collect(1.0:8.0)
    ws = lhl(view(J, :, :))
    lhl_shift!(ws, 1.0, -0.1)
    W = Matrix(I - 0.1 * J)

    x = lhl_ldivH!(copy(b), ws)
    @test x ≈ W' \ b
    @test lhl_ldivH!(view(copy(b), :), ws) ≈ x
    @test lhl_refineH!(copy(x), W, b, ws, 1) ≈ W' \ b rtol = 1.0e-10

    x0 = collect(-4.0:3.0)
    transformed = copy(x0)
    @test applyZH!(transformed, ws) === transformed
    @test applyZinvH!(transformed, ws) === transformed
    @test transformed ≈ x0

    # a complex shift held against the real reduction
    sh = LHLShift{ComplexF64}(ws)
    τ = -0.05 + 0.02im
    lhl_shift!(sh, ws, 1.0, τ)
    Wc = Matrix(I + τ * J)
    zc = lhl_ldivH!(ComplexF64.(b), sh, ws)
    @test zc ≈ Wc' \ b
    @test lhl_refineH!(zc, Wc, ComplexF64.(b), sh, ws, 1) === zc
    @test Wc' * zc ≈ b rtol = 1.0e-10
end
