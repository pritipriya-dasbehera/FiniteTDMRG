using MKL
using FiniteTDMRG
using CairoMakie
using ITensors, ITensorMPS

# -----------------------------------------------------------------------
# plot_sqw.jl
#
# Compute and plot S(q,omega) via:
#   (a) purification tDMRG
#   (b) exact diagonalization
#
# Layout: three panels side by side
#   [tDMRG S(q,omega)]  |  [ED S(q,omega)]  |  [difference]
# -----------------------------------------------------------------------

# ── Parameters ──────────────────────────────────────────────────────────
N     = 15        # odd → center site i0 = 6 is well-defined
beta  = 10.0
h     = 0.0
tau   = 0.05      # imaginary time step
dt    = 0.05      # real time step
tmax  = 1.0      # max real time; frequency resolution Δomega ≈ 2π/tmax
sigma = tmax / 4  # Gaussian window width

i0    = (N + 1) ÷ 2   # center site (= 6 for N=11)

trunc_thermal = TruncationParams(1e-14, 100)
trunc_real    = TruncationParams(1e-12, 300)

# ── Purification: thermal state ─────────────────────────────────────────
println("Preparing thermal state β=$beta, N=$N ...")
sites   = doubled_sites(N)
psi0    = beta0_state(sites)
psi_b   = thermal_state(psi0, sites, beta; tau=tau, h=h, trunc=trunc_thermal)
println("  bond dims: ", maxlinkdim(psi_b))

# ── tDMRG: C(j, t) ──────────────────────────────────────────────────────
println("Computing C(j,t) via tDMRG ...")
times, C_jt_dmrg = realtime_correlation_allsites(
    psi_b, sites, i0;
    dt=dt, tmax=tmax, h=h, trunc=trunc_real
)
println("  done. $(size(C_jt_dmrg, 2)) time steps, bond dim growth tracked.")

# ── tDMRG: S(q, omega) ──────────────────────────────────────────────────────
q_dmrg, omega_dmrg, Sqw_dmrg = compute_sqw(C_jt_dmrg, times, i0; sigma=sigma)

# ── ED: C(j, t) and S(q, omega) ─────────────────────────────────────────────
# println("Computing C(j,t) via ED ...")
# ed = ed_heisenberg(N; h=h)
# q_ed, omega_ed, Sqw_ed = ed_sqw(beta, ed; dt=dt, tmax=tmax, sigma=sigma)
# println("  done.")

# ── Difference ───────────────────────────────────────────────────────────
# diff = Sqw_dmrg .- Sqw_ed
# max_err = maximum(abs.(diff))
# println("Max |tDMRG - ED| in S(q,omega) = $max_err")

# ── Color scale: shared across tDMRG and ED panels ───────────────────────
vmax = max(maximum(Sqw_dmrg), maximum(Sqw_ed))
vmin = 0.0

# ── Plot ─────────────────────────────────────────────────────────────────
fig = Figure(size=(600, 500))

# Shared colormap
cmap = :inferno

ax1 = Axis(fig[1, 1],
    xlabel = "q",
    ylabel = "omega",
    title  = "tDMRG  S(q,omega)   N=$N, β=$beta",
    xticks = ([-π, -π/2, 0, π/2, π], ["-π", "-π/2", "0", "π/2", "π"]),
)

# ax2 = Axis(fig[1, 2],
#     xlabel = "q",
#     ylabel = "omega",
#     title  = "ED  S(q,omega)",
#     xticks = ([-π, -π/2, 0, π/2, π], ["-π", "-π/2", "0", "π/2", "π"]),
# )
#
# ax3 = Axis(fig[1, 3],
#     xlabel = "q",
#     ylabel = "omega",
#     title  = "Difference  (tDMRG − ED)",
#     xticks = ([-π, -π/2, 0, π/2, π], ["-π", "-π/2", "0", "π/2", "π"]),
# )

# S(q,omega) is indexed [q_idx, omega_idx]; heatmap expects (x, y, z) = (q, omega, S)
hm1 = heatmap!(ax1, q_dmrg, omega_dmrg, Sqw_dmrg;
    colormap=cmap, colorrange=(vmin, vmax))

# hm2 = heatmap!(ax2, q_ed, omega_ed, Sqw_ed;
#     colormap=cmap, colorrange=(vmin, vmax))

# Symmetric colormap for the difference panel
# diff_max = max(abs(minimum(diff)), abs(maximum(diff)))
# hm3 = heatmap!(ax3, q_dmrg, omega_dmrg, diff;
#     colormap=:RdBu, colorrange=(-diff_max, diff_max))

Colorbar(fig[1, 2], hm1; label="S(q,omega)")
# Colorbar(fig[1, 5], hm3; label="Δ S(q,omega)")

# ── omega window: focus on the physically relevant range ─────────────────────
# The Gaussian window already suppresses high-omega noise, but we clip the
# y-axis to [−omega_cut, omega_cut] to avoid showing the near-zero noise floor.
omega_cut = π * 10   # adjust as needed (≈ bandwidth for Heisenberg chain)
for ax in (ax1, ax2, ax3)
    ylims!(ax, -omega_cut, omega_cut)
end

mkpath("results")
outfile = "results/sqw_N$(N)_b$(beta).png"
save(outfile, fig)
display(fig)
println("Saved → $outfile")
