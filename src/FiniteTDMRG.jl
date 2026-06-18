module FiniteTDMRG

# -----------------------------------------------------------------------
# FiniteTDMRG
#
# Finite-temperature DMRG via the purification (thermofield) approach.
#
# Module layout
# ─────────────
# PurifiedState    — doubled Hilbert space construction and β=0 state
# Hamiltonian      — unified Trotter gate builder + model submodules
#   └ Heisenberg   — bond Hamiltonian and MPO for the Heisenberg chain
# Dynamics         — thermal state prep + real-time correlators + observables
# SpectralFunction — C(j,t) → S(q,ω) via spatial + temporal FFT
# ExactDiag        — small-system ED reference (no ITensors dependency)
#
# Typical workflow
# ────────────────
#   using FiniteTDMRG
#
#   N     = 11   # odd → center site well-defined
#   beta  = 2.0
#   sites = doubled_sites(N)
#   psi0  = beta0_state(sites)
#   psi_b = thermal_state(psi0, sites, beta; tau=0.05, h=0.0)
#
#   i0             = (N+1) ÷ 2
#   times, C_jt    = realtime_correlation_allsites(psi_b, sites, i0; dt=0.05, tmax=10.0)
#   q, ω, Sqw      = compute_sqw(C_jt, times)
# -----------------------------------------------------------------------

include("PurifiedState.jl")
include("Hamiltonian.jl")
include("Dynamics.jl")
include("SpectralFunction.jl")
include("ExactDiag.jl")

using .PurifiedState
using .Hamiltonian
using .Dynamics
using .SpectralFunction
using .ExactDiag

export
    # PurifiedState
    doubled_sites,
    singlet_gate,
    beta0_state,

    # Hamiltonian (model submodules accessed as Hamiltonian.Heisenberg.*)
    trotter_gates,
    Hamiltonian,

    # Dynamics
    TruncationParams,
    thermal_state,
    realtime_correlation,
    realtime_correlation_allsites,
    mz,
    szsz,

    # SpectralFunction
    spatial_ft,
    apply_window,
    temporal_ft,
    compute_sqw,

    # ExactDiag
    ed_heisenberg,
    ed_site_operator,
    ed_szsz,
    ed_szsz_t,
    ed_szsz_curve,
    ed_gs_szsz_t,
    ed_gs_szsz_curve,
    ed_cjt,
    ed_cjt_gs,
    ed_sqw

end # module FiniteTDMRG
