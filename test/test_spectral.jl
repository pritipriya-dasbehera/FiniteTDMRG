using Test
using FiniteTDMRG
using FFTW

@testset "SpectralFunction" begin

    N     = 11
    dt    = 0.05
    tmax  = 4.0
    times = collect(0.0:dt:tmax)
    T     = length(times)

    q0    = π / 2
    ω0    = 2.0
    sigma = tmax / 4

    # ── Synthetic C(j,t): standing wave mode n0
    #    sin(k0 * j) * exp(-im * ω0 * t) * exp(-t²/2σ²)
    # If i0=1 is used, the spatial phase reference matches the input
    # exactly and the peak should land at exactly (k₀, ω₀) in the positive sector.
    n0 = 3
    ks = [π * n / (N + 1) for n in 1:N]
    k0 = ks[n0]
    C_jt  = ComplexF64[
        sin(k0 * j) * exp(-im * ω0 * t) * exp(-t^2 / (2sigma^2))
        for j in 1:N, t in times
    ]

    q_vals, ω_vals, S_qw = compute_sqw(C_jt, times, 1; sigma=sigma, shift=true)

    @testset "Output sizes are correct" begin
        @test length(q_vals)  == 2N + 3
        @test length(ω_vals)  == T + 1
        @test size(S_qw)      == (2N + 3, T + 1)
    end

    @testset "No NaNs or Infs" begin
        @test all(isfinite, S_qw)
    end

    @testset "Peak location matches input (k₀, ω₀) with i0=1" begin
        # Find peak in the positive physical standing-wave modes: q_vals[2:(N+1)]
        S_pos = S_qw[2:(N+1), :]
        q_pos = q_vals[2:(N+1)]

        idx    = argmax(S_pos)
        q_peak = q_pos[idx[1]]
        ω_peak = ω_vals[idx[2]]

        dq = abs(q_vals[2] - q_vals[1])
        dω = abs(ω_vals[2] - ω_vals[1])

        @test abs(q_peak - k0) <= dq + 1e-10
        @test abs(ω_peak - ω0) <= dω + 1e-10
    end

    @testset "Peak dominates: S(q₀,ω₀) >> off-peak values" begin
        idx       = argmax(S_qw)
        peak_val  = S_qw[idx]
        rest      = deleteat!(vec(copy(S_qw)), LinearIndices(S_qw)[idx])
        rms_rest  = sqrt(sum(abs2, rest) / length(rest))
        @test peak_val > 10 * rms_rest
    end

    @testset "Sum rule: total spectral weight is positive and finite" begin
        dq    = abs(q_vals[2] - q_vals[1])
        dω    = abs(ω_vals[2] - ω_vals[1])
        total = sum(S_qw) * dq * dω
        @test total > 0
        @test isfinite(total)
    end

    @testset "Linearity: scaling C_jt scales S(q,ω) by same factor" begin
        _, _, S2 = compute_sqw(2 .* C_jt, times, 1; sigma=sigma, shift=true)
        @test maximum(abs.(S2 .- 2 .* S_qw)) < 1e-10
    end

    @testset "shift=false gives same data, different axis ordering" begin
        q_us, ω_us, S_us = compute_sqw(C_jt, times, 1; sigma=sigma, shift=false)
        @test sum(S_us) ≈ sum(S_qw) atol=1e-10
        @test size(S_us) == size(S_qw)
    end

    # -------------------------------------------------------------------
    # Regression test for the i0-phase bug:
    #
    # A plane wave C(j,t) = e^{iq₀(j-i0)} e^{-iω₀t} w(t), referenced to an
    # ARBITRARY source site i0 ≠ 1, must still produce its peak at
    # exactly (q₀, ω₀) when compute_sqw is called with that same i0.
    #
    # Before the fix, spatial_ft used the lab-frame phase e^{iqj}, which
    # left a residual e^{iq·i0} factor that, after temporal_ft's real
    # part, rotated weight between +ω and -ω in a q-dependent way and
    # shifted/destroyed the peak for i0 ≠ 1.
    # -------------------------------------------------------------------
    @testset "Peak location is correct for i0 != 1 (regression)" begin
        i0 = (N + 1) ÷ 2   # center site, same convention as realtime_correlation_allsites

        # Standing wave cross-correlator: sin(k0 * j) * sin(k0 * i0)
        C_jt_i0 = ComplexF64[
            sin(k0 * j) * sin(k0 * i0) * exp(-im * ω0 * t) * exp(-t^2 / (2sigma^2))
            for j in 1:N, t in times
        ]

        q_i0, ω_i0, S_i0 = compute_sqw(C_jt_i0, times, i0; sigma=sigma, shift=true)

        S_pos  = S_i0[2:(N+1), :]
        q_pos  = q_i0[2:(N+1)]

        idx    = argmax(S_pos)
        q_peak = q_pos[idx[1]]
        ω_peak = ω_i0[idx[2]]

        dq = abs(q_i0[2] - q_i0[1])
        dω = abs(ω_i0[2] - ω_i0[1])

        @test abs(q_peak - k0) <= dq + 1e-10
        @test abs(ω_peak - ω0) <= dω + 1e-10
    end

    # -------------------------------------------------------------------
    # A chain mirror-symmetric about i0 (C(j,t) = C(2i0-j, t)) must give
    # S(q,ω) = S(-q,ω). This is the physical symmetry expected for an
    # odd-N open chain with the excitation at the center site.
    # -------------------------------------------------------------------
    @testset "Mirror symmetry about i0 implies S(q,ω) = S(-q,ω)" begin
        i0 = (N + 1) ÷ 2

        # Build a C(j,t) that is symmetric under j -> 2*i0 - j
        f(d, t) = exp(-d^2/4) * cos(1.3 * t) * exp(-t^2 / (2sigma^2))
        C_sym = ComplexF64[ f(j - i0, t) for j in 1:N, t in times ]

        q_s, ω_s, S_s = compute_sqw(C_sym, times, i0; sigma=sigma, shift=true)

        # S(q,ω) and S(-q,ω) should match: reverse the q axis and compare
        S_reversed = S_s[end:-1:1, :]

        @test maximum(abs.(S_s .- S_reversed)) < 1e-8 * maximum(abs.(S_s))
    end

    @testset "ED S(q,ω) pipeline: shape and finiteness" begin
        ed = ed_heisenberg(5)
        q, ω, Sqw = ed_sqw(1.0, ed; dt=0.1, tmax=2.0)
        @test size(Sqw, 1) == 2 * 5 + 3
        @test all(isfinite, Sqw)
    end

    @testset "ED S(q,ω): integrated weight is positive" begin
        ed  = ed_heisenberg(5)
        q, ω, Sqw = ed_sqw(1.0, ed; dt=0.1, tmax=2.0)
        dω  = abs(ω[2] - ω[1])
        dq  = abs(q[2] - q[1])
        @test sum(Sqw) * dq * dω > 0
    end

    @testset "ED S(q,ω): mirror symmetry S(q,ω)=S(-q,ω)" begin
        # The Heisenberg chain with odd N and center-site convention
        # should produce a mirror-symmetric S(q,ω) about q=0.
        ed  = ed_heisenberg(5)
        q, ω, Sqw = ed_sqw(1.0, ed; dt=0.1, tmax=2.0)
        S_reversed = Sqw[end:-1:1, :]
        @test maximum(abs.(Sqw .- S_reversed)) < 1e-6 * maximum(abs.(Sqw))
    end

end
