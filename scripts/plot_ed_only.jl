using FiniteTDMRG
using CairoMakie

# ── Parameters matching heis_sqw_obc.jl ──────────────────────────────────
N     = 10       # even system size!
beta  = nothing      # simulate finite temperature (e.g. beta=2.0) or nothing (ground state)
h     = 0.0
dt    = 0.50      # Nyquist limit for ωmax=4.0 requires dt < π/4 ≈ 0.785. dt=0.2 is safe.
tmax  = 24.0     # Tmax = 10.0 / η

# ── ED: C(j, t) and S(q, omega) ─────────────────────────────────────────────
println("Computing C(j,t) via ED...")
ed = ed_heisenberg(N; h=h)

# Dense frequency grid matching heis_sqw_obc.jl
omega_vals = collect(LinRange(-4.0, 4.0, 400))

if isodd(N)
    i0 = (N + 1) ÷ 2
    if isnothing(beta)
        println("Using ground-state algorithm (beta = nothing) for N=$N")
        times, C_jt = ed_cjt_gs(ed; dt=dt, tmax=tmax, i0=i0)
        plot_title = "ED S(q,omega) [OBC Standing Wave, T=0 limit, N=$N]"
        outfile = "results/ed_only_N$(N)_gs.png"
    else
        println("Using finite-T algorithm (beta = $beta) for N=$N")
        times, C_jt = ed_cjt(beta, ed; dt=dt, tmax=tmax, i0=i0)
        plot_title = "ED S(q,omega) [OBC Standing Wave, beta = $beta, N=$N]"
        outfile = "results/ed_only_N$(N)_b$(beta).png"
    end

    println("Performing Fourier transform...")
    q_ed, omega_ed, Sqw_ed = compute_sqw(
        C_jt, times, i0;
        η = 0.08,
        omega_vals = omega_vals,
        window_type = :none,
        sigma = nothing
    )
else
    iL = N ÷ 2
    iR = N ÷ 2 + 1
    if isnothing(beta)
        println("Using ground-state algorithm (beta = nothing) for even N=$N...")
        times, C_jt_L = ed_cjt_gs(ed; dt=dt, tmax=tmax, i0=iL)
        times, C_jt_R = ed_cjt_gs(ed; dt=dt, tmax=tmax, i0=iR)
        plot_title = "ED S(q,omega) [OBC Standing Wave, T=0, N=$N, Combined]"
        outfile = "results/ed_only_N$(N)_gs.png"
    else
        println("Using finite-T algorithm (beta = $beta) for even N=$N...")
        times, C_jt_L = ed_cjt(beta, ed; dt=dt, tmax=tmax, i0=iL)
        times, C_jt_R = ed_cjt(beta, ed; dt=dt, tmax=tmax, i0=iR)
        plot_title = "ED S(q,omega) [OBC Standing Wave, beta = $beta, N=$N, Combined]"
        outfile = "results/ed_only_N$(N)_b$(beta).png"
    end

    println("Performing Fourier transform for left-center site i0 = $iL...")
    q_ed, omega_ed, Sqw_L = compute_sqw(
        C_jt_L, times, iL;
        η = 0.08,
        omega_vals = omega_vals,
        window_type = :none,
        sigma = nothing
    )

    println("Performing Fourier transform for right-center site i0 = $iR...")
    _, _, Sqw_R = compute_sqw(
        C_jt_R, times, iR;
        η = 0.08,
        omega_vals = omega_vals,
        window_type = :none,
        sigma = nothing
    )

    # Average the resulting S(q, omega)
    Sqw_ed = 0.5 .* (Sqw_L + Sqw_R)
end
println("  done.")

# ── Plot ─────────────────────────────────────────────────────────────────
fig = Figure(size=(800, 600))
cmap = :inferno
vmax = maximum(Sqw_ed)
vmin = 0.0

ax = Axis(fig[1, 1],
    xlabel = "q",
    ylabel = "omega (units of J)",
    title  = plot_title,
    xticks = ([0, π/2, π, 3π/2, 2π], ["0", "π/2", "π", "3π/2", "2π"]),
)

hm = heatmap!(ax, q_ed, omega_ed, Sqw_ed;
    colormap=cmap, colorrange=(vmin, vmax))

Colorbar(fig[1, 2], hm; label="S(q,omega)")

# Focus on the physical range ω ∈ [0, 4.0]
ylims!(ax, 0.0, 4.0)

mkpath("results")
save(outfile, fig)
println("Saved → $outfile")


