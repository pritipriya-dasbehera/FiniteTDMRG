module Dynamics

using ITensors
using ITensorMPS

using ..Hamiltonian
using ..Hamiltonian.Heisenberg: build_mpo

export TruncationParams
export thermal_state
export realtime_correlation
export mz, szsz

# -----------------------------------------------------------------------
# TruncationParams
#
# Bundles the two MPS truncation knobs that appear in every apply() call.
# Pass a single struct rather than threading cutoff/maxdim everywhere.
# -----------------------------------------------------------------------

"""
    TruncationParams(cutoff, maxdim)

MPS truncation settings forwarded to `ITensors.apply`.

# Fields
- `cutoff  :: Float64`  — singular-value cutoff
- `maxdim  :: Int`      — maximum bond dimension

# Example
```julia
trunc = TruncationParams(1e-12, 200)
thermal_state(psi0, sites, beta; trunc=trunc)
```
"""
struct TruncationParams
    cutoff :: Float64
    maxdim :: Int
end

TruncationParams() = TruncationParams(1e-12, 200)

# -----------------------------------------------------------------------
# Thermal state preparation
#
# Starting from the β=0 purified MPS, apply imaginary-time Trotter gates
# for nsteps = round(β / 2τ) steps.  The factor of 2 comes from the
# purification identity:
#
#   e^{-β H/2} |I⟩ / ‖…‖  represents  ρ(β) = e^{-βH} / Z(β)
#
# so advancing by τ in imaginary time cools the state by Δβ = 2τ.
# -----------------------------------------------------------------------

"""
    thermal_state(psi0, sites, beta;
                  tau=0.05, trunc=TruncationParams(),
                  model=Hamiltonian.Heisenberg, kwargs...) -> MPS

Cool the β=0 purified state `psi0` to inverse temperature `beta`
via imaginary-time Trotter evolution with step size `tau`.

`kwargs` are forwarded to `Hamiltonian.trotter_gates` (e.g. `h=0.5`).
"""
function thermal_state(
    psi0::MPS,
    sites::Vector{<:Index},
    beta::Real;
    tau::Float64=0.05,
    trunc::TruncationParams=TruncationParams(),
    model=Hamiltonian.Heisenberg,
    kwargs...
)
    psi    = copy(psi0)
    gates  = Hamiltonian.trotter_gates(sites, tau; model=model, kwargs...)
    nsteps = round(Int, beta / (2tau))

    for _ in 1:nsteps
        psi = apply(gates, psi; cutoff=trunc.cutoff, maxdim=trunc.maxdim)
        normalize!(psi)
    end

    return psi
end

# -----------------------------------------------------------------------
# Real-time dynamical correlator
#
# Computes the retarded spin-spin correlation function:
#
#   C(t) = ⟨Sᵢᶻ(t) Sᵢᶻ(0)⟩_β  =  ⟨ψ_t| Sᵢᶻ |φ_t⟩ / Z(β)
#
# where
#   |φ⟩  = Sᵢᶻ |ψ(β)⟩           — excitation applied at t=0
#   |ψ_t⟩, |φ_t⟩                 — both states evolved forward by e^{-iHt}
#   Z(β) = ⟨ψ(β)|ψ(β)⟩          — norm² of the purified state = partition fn
#
# Evolving both bra and ket avoids the need to compute ⟨ψ|e^{+iHt} Sz e^{-iHt}|ψ⟩
# at each step; instead the operator stays fixed and both states move.
# -----------------------------------------------------------------------

"""
    realtime_correlation(psi, sites, i;
                         dt=0.05, tmax=10.0,
                         trunc=TruncationParams(),
                         model=Hamiltonian.Heisenberg,
                         kwargs...)
    -> (times::Vector{Float64}, corrs::Vector{ComplexF64})

Compute C(t) = ⟨Sᵢᶻ(t)Sᵢᶻ(0)⟩ from the purified state `psi`.

Both the excited state |φ⟩ = Sᵢᶻ|ψ⟩ and the reference state |ψ⟩ are
evolved forward with the same real-time Trotter gates, and the correlator
is normalized by Z(β) = ‖psi‖².

`kwargs` are forwarded to `Hamiltonian.trotter_gates` (e.g. `h=0.5`).
"""
function realtime_correlation(
    psi::MPS,
    sites::Vector{<:Index},
    i::Int;
    dt::Float64=0.05,
    tmax::Float64=10.0,
    trunc::TruncationParams=TruncationParams(),
    model=Hamiltonian.Heisenberg,
    kwargs...
)
    gates = Hamiltonian.trotter_gates(sites, im * dt; model=model, kwargs...)

    # Partition function: norm² of the unnormalized purified state
    # For a normalized psi this equals 1, but after imaginary-time evolution
    # without final normalization it encodes Z(β).  We accept either convention
    # by always computing it explicitly here.
    norm_sq = real(inner(psi', psi))

    # |φ⟩ = Sᵢᶻ |ψ⟩  — excitation at physical site i (doubled index 2i-1)
    p     = 2i - 1
    phi   = apply(op("Sz", sites[p]), psi, [p])

    psi_t = copy(psi)

    times = Float64[]
    corrs = ComplexF64[]
    t     = 0.0

    while t <= tmax + 1e-12
        push!(times, t)

        # C(t) = ⟨ψ_t| Sᵢᶻ |φ_t⟩ / Z(β)
        c = inner(psi_t', apply(op("Sz", sites[p]), phi, [p])) / norm_sq
        push!(corrs, c)

        # Advance both states by dt
        phi   = apply(gates, phi;   cutoff=trunc.cutoff, maxdim=trunc.maxdim)
        psi_t = apply(gates, psi_t; cutoff=trunc.cutoff, maxdim=trunc.maxdim)

        t += dt
    end

    return times, corrs
end

# -----------------------------------------------------------------------
# Observables
# -----------------------------------------------------------------------

"""
    mz(psi, sites) -> Float64

Mean magnetization per physical spin: (1/N) Σᵢ ⟨Sᵢᶻ⟩.
Only physical sites (odd indices) are included.
"""
function mz(psi::MPS, sites::Vector{<:Index})
    N    = length(sites) ÷ 2
    vals = expect(psi, "Sz")
    return sum(vals[1:2:end]) / N
end

"""
    szsz(psi, sites, i, j) -> Float64

Equal-time spin-spin correlator ⟨Sᵢᶻ Sⱼᶻ⟩ between physical spins i and j.
Uses `correlation_matrix` restricted to the physical sites between i and j.
"""
function szsz(psi::MPS, sites::Vector{<:Index}, i::Int, j::Int)
    pi = 2i - 1
    pj = 2j - 1

    # correlation_matrix requires pi <= pj
    if pi > pj
        pi, pj = pj, pi
    end

    C = correlation_matrix(psi, "Sz", "Sz"; sites=pi:2:pj)

    return real(C[1, end])
end

end # module Dynamics
