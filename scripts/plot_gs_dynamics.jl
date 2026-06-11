using MKL
using FiniteTDMRG
using ITensors
using ITensorMPS
using CairoMakie

# -----------------------------------------------------------------------
# plot_gs_dynamics.jl
#
# Compute the ground-state dynamical correlator
#
#   C(t) = ⟨ψ₀| Sᵢᶻ(t) Sᵢᶻ(0) |ψ₀⟩
#
# with both tDMRG (via purification) and ED, then compare.
# -----------------------------------------------------------------------

# ── Parameters ──────────────────────────────────────────────────────────
N     = 8
h     = 0.0
dt    = 0.05
tmax  = 4.0
i     = N ÷ 2       # probe site
trunc = TruncationParams(1e-12, 200)

# ── tDMRG ground state ───────────────────────────────────────────────────
sites = doubled_sites(N)
H_mpo = Hamiltonian.Heisenberg.build_mpo(sites; h=h)

psi0  = random_mps(sites; linkdims=4)

sweeps = Sweeps(10)
maxdim!(sweeps, 10, 20, 50, 100)
cutoff!(sweeps, 1e-12)

E0, psi_gs = dmrg(H_mpo, psi0, sweeps; outputlevel=0)

println("Ground state energy: E₀ = $E0")

# ── tDMRG real-time correlator ───────────────────────────────────────────
ts_dmrg, Cs_dmrg = realtime_correlation(
    psi_gs, sites, i;
    dt=dt, tmax=tmax, h=h, trunc=trunc
)

# ── ED reference ─────────────────────────────────────────────────────────
ed = ed_heisenberg(N; h=h)

ts_ed, Cs_ed = ed_gs_szsz_curve(i, ed; dt=dt, tmax=tmax)

# ── Error metric ─────────────────────────────────────────────────────────
err = maximum(abs.(Cs_dmrg .- Cs_ed[1:length(Cs_dmrg)]))
println("Max |tDMRG - ED| = $err")

# ── Plot ─────────────────────────────────────────────────────────────────
fig = Figure(size=(800, 500))

ax = Axis(fig[1, 1],
    xlabel = "t",
    ylabel = L"\langle S_i^z(t) S_i^z(0) \rangle",
    title  = "Ground-state dynamics  N=$N, h=$h, site $i"
)

lines!(ax, ts_ed,   real.(Cs_ed),   linewidth=3,  label="ED  Re")
lines!(ax, ts_ed,   imag.(Cs_ed),   linewidth=3,  linestyle=:dash, label="ED  Im")
scatter!(ax, ts_dmrg, real.(Cs_dmrg), markersize=6, label="tDMRG Re")
scatter!(ax, ts_dmrg, imag.(Cs_dmrg), markersize=6, marker=:diamond, label="tDMRG Im")

axislegend(ax; position=:rt)

mkpath("results")
save("results/gs_dynamics_N$(N).png", fig)
display(fig)

println("Saved → results/gs_dynamics_N$(N).png")
