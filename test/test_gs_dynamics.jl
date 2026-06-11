using Test
using FiniteTDMRG
using ITensors
using ITensorMPS

@testset "Ground-state tDMRG dynamics" begin

    N     = 4
    h     = 0.0
    dt    = 0.05
    tmax  = 2.0
    i     = N ÷ 2
    trunc = TruncationParams(1e-12, 100)

    sites = doubled_sites(N)
    H_mpo = Hamiltonian.Heisenberg.build_mpo(sites; h=h)

    psi0   = random_mps(sites; linkdims=2)
    sweeps = Sweeps(6)
    maxdim!(sweeps, 10, 20, 50)
    cutoff!(sweeps, 1e-12)
    _, psi_gs = dmrg(H_mpo, psi0, sweeps; outputlevel=0)

    ts_dmrg, Cs_dmrg = realtime_correlation(
        psi_gs, sites, i; dt=dt, tmax=tmax, h=h, trunc=trunc
    )

    ed = ed_heisenberg(N; h=h)
    ts_ed, Cs_ed = ed_gs_szsz_curve(i, ed; dt=dt, tmax=tmax)

    @testset "tDMRG vs ED max error < 1e-3" begin
        err = maximum(abs.(Cs_dmrg .- Cs_ed[1:length(Cs_dmrg)]))
        @test err < 1e-3
    end

    @testset "C(t=0) is real and positive" begin
        @test abs(imag(Cs_dmrg[1])) < 1e-8
        @test real(Cs_dmrg[1]) > 0
    end

end
