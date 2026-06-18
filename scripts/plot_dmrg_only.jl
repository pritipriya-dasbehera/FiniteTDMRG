using MKL
using FiniteTDMRG
using ITensors, ITensorMPS
using CairoMakie

# ── Parameters ──────────────────────────────────────────────────────────
N     = 9        # odd → center site i0 = 5 is well-defined
beta  = 10.0  # simulate finite temperature (e.g. beta=2.0) or nothing (ground state)
h     = 0.0
tau   = 0.05      # imaginary time step
dt    = 0.50      # real time step
tmax  = 12.0     # max real time
i0    = (N + 1) ÷ 2

trunc_thermal = TruncationParams(1e-14, 100)
trunc_real    = TruncationParams(1e-12, 300)

# ── Prepare Initial State ────────────────────────────────────────────────
sites = doubled_sites(N)

if isnothing(beta)
    println("Preparing ground state via DMRG (beta = nothing)...")
    H_mpo = Hamiltonian.Heisenberg.build_mpo(sites; h=h)
    psi0 = random_mps(sites; linkdims=4)
    sweeps = Sweeps(10)
    maxdim!(sweeps, 10, 20, 50, 100)
    cutoff!(sweeps, 1e-12)
    E0, psi = dmrg(H_mpo, psi0, sweeps; outputlevel=0)
    println("  Ground state energy: E₀ = $E0")
    
    plot_title = "tDMRG S(q,omega) [OBC Standing Wave, T=0 limit]"
    outfile = "results/dmrg_only_N$(N)_gs.png"
else
    println("Preparing thermal state β=$beta via purification...")
    psi0 = beta0_state(sites)
    psi = thermal_state(psi0, sites, beta; tau=tau, h=h, trunc=trunc_thermal)
    println("  bond dims: ", maxlinkdim(psi))
    
    plot_title = "tDMRG S(q,omega) [OBC Standing Wave, beta = $beta]"
    outfile = "results/dmrg_only_N$(N)_b$(beta).png"
end

# ── tDMRG: C(j, t) ──────────────────────────────────────────────────────
println("Computing C(j,t) via tDMRG...")
times, C_jt = realtime_correlation_allsites(
    psi, sites, i0;
    dt=dt, tmax=tmax, h=h, trunc=trunc_real
)
println("  done. $(size(C_jt, 2)) time steps.")

# Dense frequency grid matching plot_ed_only.jl
omega_vals = collect(LinRange(-4.0, 4.0, 400))

# ── Fourier Transform: S(q, omega) ──────────────────────────────────────
println("Performing Fourier transform...")
q_dmrg, omega_dmrg, Sqw_dmrg = compute_sqw(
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
vmax = maximum(Sqw_dmrg)
vmin = 0.0

ax = Axis(fig[1, 1],
    xlabel = "q",
    ylabel = "omega (units of J)",
    title  = plot_title,
    xticks = ([0, π/2, π, 3π/2, 2π], ["0", "π/2", "π", "3π/2", "2π"]),
)

hm = heatmap!(ax, q_dmrg, omega_dmrg, Sqw_dmrg;
    colormap=cmap, colorrange=(vmin, vmax))

Colorbar(fig[1, 2], hm; label="S(q,omega)")

# Focus on the physical range ω ∈ [0, 4.0]
ylims!(ax, 0.0, 4.0)

mkpath("results")
save(outfile, fig)
println("Saved → $outfile")
