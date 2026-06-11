using Test
using LinearAlgebra
using FiniteTDMRG

@testset "ExactDiag" begin

    N    = 4
    beta = 1.0
    i    = N ÷ 2

    ed = ed_heisenberg(N)

    @testset "Eigenvalues are sorted" begin
        @test issorted(ed.evals)
    end

    @testset "Hamiltonian is Hermitian" begin
        @test norm(ed.H - ed.H') < 1e-12
    end

    @testset "Equal-time vs t=0 dynamic correlator" begin
        C_static  = ed_szsz(beta, i, i, ed)
        C_dynamic = real(ed_szsz_t(beta, i, i, 0.0, ed))
        @test abs(C_static - C_dynamic) / abs(C_static) < 1e-10
    end

    @testset "Ground-state correlator is real at t=0" begin
        C0 = ed_gs_szsz_t(i, 0.0, ed)
        @test abs(imag(C0)) < 1e-12
    end

    @testset "C(t=0) >= 0 for diagonal correlator" begin
        # ⟨Sᵢᶻ²⟩_β = 1/4 * Tr[e^{-βH}] / Z > 0
        @test real(ed_szsz_t(beta, i, i, 0.0, ed)) > 0
    end

end
