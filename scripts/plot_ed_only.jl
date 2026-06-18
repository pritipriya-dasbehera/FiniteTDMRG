using FiniteTDMRG
using CairoMakie

# ── Parameters matching heis_sqw_obc.jl ──────────────────────────────────
N     = 11        # odd → center site i0 = 5 is well-defined
beta  = 2.0      # simulate finite temperature (e.g. beta=2.0) or nothing (ground state)
h     = 0.0
dt    = 0.50      # Nyquist limit for ωmax=4.0 requires dt < π/4 ≈ 0.785. dt=0.2 is safe.
tmax  = 12.0     # Tmax = 10.0 / η
i0    = (N + 1) ÷ 2

# ── ED: C(j, t) and S(q, omega) ─────────────────────────────────────────────
println("Computing C(j,t) via ED...")
ed = ed_heisenberg(N; h=h)

if isnothing(beta)
    println("Using ground-state algorithm (beta = nothing)")
    times, C_jt = ed_cjt_gs(ed; dt=dt, tmax=tmax)
    plot_title = "ED S(q,omega) [OBC Standing Wave, T=0 limit]"
    outfile = "results/ed_only_N$(N)_gs.png"
else
    println("Using finite-T algorithm (beta = $beta)")
    times, C_jt = ed_cjt(beta, ed; dt=dt, tmax=tmax)
    plot_title = "ED S(q,omega) [OBC Standing Wave, beta = $beta]"
    outfile = "results/ed_only_N$(N)_b$(beta).png"
end

# Dense frequency grid matching heis_sqw_obc.jl
omega_vals = collect(LinRange(-4.0, 4.0, 400))

println("Performing Fourier transform...")
q_ed, omega_ed, Sqw_ed = compute_sqw(
    C_jt, times, i0;
    η = 0.08,
    omega_vals = omega_vals,
    window_type = :none,
    sigma = nothing
)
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

