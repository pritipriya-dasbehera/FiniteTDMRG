module FiniteTDMRG

# -----------------------------------------------------------------------
# FiniteTDMRG
#
# Finite-temperature DMRG via the purification (thermofield) approach.
#
# The density matrix ρ(β) = e^{-βH}/Z is represented as a pure state
# in a doubled Hilbert space (physical ⊗ ancilla), cooled from β=0
# via imaginary-time Trotter evolution.  Real-time dynamics are then
# computed by evolving both the reference and excited states forward
# with the same Trotter gates.
#
# Module layout
# ─────────────
# PurifiedState  — doubled Hilbert space construction and β=0 state
# Hamiltonian    — unified Trotter gate builder + model submodules
#   └ Heisenberg — bond Hamiltonian and MPO for the Heisenberg chain
# Dynamics       — thermal state prep + real-time correlators + observables
# ExactDiag      — small-system ED reference (no ITensors dependency)
#
# Typical workflow
# ────────────────
#   using FiniteTDMRG
#
#   N     = 12
#   beta  = 2.0
#   sites = doubled_sites(N)
#   psi0  = beta0_state(sites)
#   psi_b = thermal_state(psi0, sites, beta; tau=0.05, h=0.0)
#   ts, Cs = realtime_correlation(psi_b, sites, N÷2; dt=0.05, tmax=10.0)
# -----------------------------------------------------------------------

include("PurifiedState.jl")
include("Hamiltonian.jl")
include("Dynamics.jl")
include("ExactDiag.jl")

using .PurifiedState
using .Hamiltonian
using .Dynamics
using .ExactDiag

# Re-export everything scripts need without qualifying module names
export
    # PurifiedState
    doubled_sites,
    singlet_gate,
    beta0_state,

    # Hamiltonian
    trotter_gates,

    # Hamiltonian.Heisenberg (accessed as Hamiltonian.Heisenberg.build_mpo)
    Hamiltonian,

    # Dynamics
    TruncationParams,
    thermal_state,
    realtime_correlation,
    mz,
    szsz,

    # ExactDiag
    ed_heisenberg,
    ed_site_operator,
    ed_szsz,
    ed_szsz_t,
    ed_szsz_curve,
    ed_gs_szsz_t,
    ed_gs_szsz_curve

end # module FiniteTDMRG
