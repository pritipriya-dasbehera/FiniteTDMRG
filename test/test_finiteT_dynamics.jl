using Test
using FiniteTDMRG

@testset "Finite-T tDMRG dynamics" begin

    N     = 4
    beta  = 1.0
    h     = 0.0
    tau   = 0.05
    dt    = 0.05
    tmax  = 2.0
    i     = N ÷ 2

    trunc_thermal = TruncationParams(1e-14, 50)
    trunc_real    = TruncationParams(1e-12, 100)

    sites   = doubled_sites(N)
    psi0    = beta0_state(sites)
    psi_b   = thermal_state(psi0, sites, beta; tau=tau, h=h, trunc=trunc_thermal)

    @testset "Thermal state is normalized" begin
        @test abs(norm(psi_b) - 1.0) < 1e-10
    end

    ts_dmrg, Cs_dmrg = realtime_correlation(
        psi_b, sites, i; dt=dt, tmax=tmax, h=h, trunc=trunc_real
    )

    ed = ed_heisenberg(N; h=h)
    ts_ed, Cs_ed = ed_szsz_curve(beta, i, i, ed; dt=dt, tmax=tmax)

    @testset "tDMRG vs ED max error < 1e-3" begin
        err = maximum(abs.(Cs_dmrg .- Cs_ed[1:length(Cs_dmrg)]))
        @test err < 1e-3
    end

    @testset "t=0 value matches static ED correlator" begin
        C_static  = ed_szsz(beta, i, i, ed)
        @test abs(real(Cs_dmrg[1]) - C_static) / abs(C_static) < 1e-2
    end

    @testset "Equal-time vs dynamic ED consistency" begin
        C_static  = ed_szsz(beta, i, i, ed)
        C_dynamic = real(ed_szsz_t(beta, i, i, 0.0, ed))
        @test abs(C_static - C_dynamic) / abs(C_static) < 1e-10
    end

end
