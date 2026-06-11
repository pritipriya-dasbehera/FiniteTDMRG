using MKL
using FiniteTDMRG
using CairoMakie

# -----------------------------------------------------------------------
# plot_finiteT_dynamics.jl
#
# Compute the finite-temperature dynamical correlator
#
#   C(t) = ⟨Sᵢᶻ(t) Sᵢᶻ(0)⟩_β
#
# via the purification tDMRG approach and compare against ED.
# -----------------------------------------------------------------------

# ── Parameters ──────────────────────────────────────────────────────────
N     = 8
beta  = 2.0
h     = 0.0
tau   = 0.05
dt    = 0.05
tmax  = 4.0
i     = N ÷ 2

trunc_thermal = TruncationParams(1e-14, 100)   # imaginary time: tighter cutoff, smaller bond dim
trunc_real    = TruncationParams(1e-12, 200)   # real time:      looser cutoff, larger bond dim

# ── Purified thermal state ───────────────────────────────────────────────
sites   = doubled_sites(N)
psi0    = beta0_state(sites)
psi_b   = thermal_state(psi0, sites, beta; tau=tau, h=h, trunc=trunc_thermal)

println("Prepared thermal state at β=$beta")

# ── tDMRG correlator ─────────────────────────────────────────────────────
ts_dmrg, Cs_dmrg = realtime_correlation(
    psi_b, sites, i;
    dt=dt, tmax=tmax, h=h, trunc=trunc_real
)

# ── ED reference ─────────────────────────────────────────────────────────
ed = ed_heisenberg(N; h=h)

ts_ed, Cs_ed = ed_szsz_curve(beta, i, i, ed; dt=dt, tmax=tmax)

# ── Error metric ─────────────────────────────────────────────────────────
err = maximum(abs.(Cs_dmrg .- Cs_ed[1:length(Cs_dmrg)]))
println("Max |tDMRG - ED| = $err")

# ── Plot ─────────────────────────────────────────────────────────────────
fig = Figure(size=(800, 500))

ax = Axis(fig[1, 1],
    xlabel = "t",
    ylabel = L"\langle S_i^z(t) S_i^z(0) \rangle_\beta",
    title  = "Finite-T dynamics  N=$N,  β=$beta,  h=$h,  site $i"
)

lines!(ax,   ts_ed,    real.(Cs_ed),    linewidth=3,           label="ED  Re")
lines!(ax,   ts_ed,    imag.(Cs_ed),    linewidth=3,  linestyle=:dash,    label="ED  Im")
scatter!(ax, ts_dmrg,  real.(Cs_dmrg),  markersize=7,          label="Purification Re")
scatter!(ax, ts_dmrg,  imag.(Cs_dmrg),  markersize=7, marker=:diamond,   label="Purification Im")

axislegend(ax; position=:rt)

mkpath("results")
save("results/finiteT_dynamics_N$(N)_b$(beta).png", fig)
display(fig)

println("Saved → results/finiteT_dynamics_N$(N)_b$(beta).png")
