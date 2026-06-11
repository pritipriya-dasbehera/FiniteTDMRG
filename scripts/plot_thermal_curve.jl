using MKL
using ITensors, ITensorMPS
using FiniteTDMRG
using CairoMakie
using ProgressMeter

# -----------------------------------------------------------------------
# plot_thermal_curve.jl
#
# Diagnostic: sweep over β from 0 to β_max, recording energy per site
# and magnetization per site at each step.  Good for verifying that the
# imaginary-time evolution is working and for locating interesting regimes.
# -----------------------------------------------------------------------

# ── Parameters ──────────────────────────────────────────────────────────
N       = 4
h       = 0.0
tau     = 0.05
nsteps  = 400       # total imaginary-time steps; β_max = 2*tau*nsteps
trunc   = TruncationParams(1e-14, 50)

# ── Setup ────────────────────────────────────────────────────────────────
sites = doubled_sites(N)
psi0  = beta0_state(sites)
H_mpo = Hamiltonian.Heisenberg.build_mpo(sites; h=h)
gates = trotter_gates(sites, tau; h=h)   # imaginary-time gates

psi   = copy(psi0)
beta  = 0.0

betas = Float64[]
Es    = Float64[]
Mzs   = Float64[]

# ── Sweep ────────────────────────────────────────────────────────────────
@showprogress "Cooling " for step in 1:nsteps
    global psi, beta

    psi = apply(gates, psi; cutoff=trunc.cutoff, maxdim=trunc.maxdim)
    normalize!(psi)

    beta += 2tau

    push!(betas, beta)
    push!(Es,    real(inner(psi', H_mpo, psi)) / N)
    push!(Mzs,   mz(psi, sites))
end

# ── Plot ─────────────────────────────────────────────────────────────────
fig = Figure(size=(900, 400))

ax1 = Axis(fig[1, 1],
    xlabel = L"$T=\frac{1}{\beta}$",
    ylabel = "E / N",
    title  = "Energy per site  (N=$N, h=$h)"
)

ax2 = Axis(fig[1, 2],
    xlabel = L"$T=\frac{1}{\beta}$",
    ylabel = "⟨Sᶻ⟩",
    title  = "Magnetization per site"
)

lines!(ax1, 1 ./betas, Es,  color=:steelblue, linewidth=2)
lines!(ax2, 1 ./betas, Mzs, color=:tomato,    linewidth=2)

save("results/thermal_curve_N$(N).png", fig)
display(fig)

println("Saved → results/thermal_curve_N$(N).png")
