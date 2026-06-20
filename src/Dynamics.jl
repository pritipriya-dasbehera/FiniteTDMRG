module Dynamics

using ITensors
using ITensorMPS
using ProgressMeter

using ..Hamiltonian
using ..Hamiltonian.Heisenberg: build_mpo

export TruncationParams
export thermal_state
export realtime_correlation
export realtime_correlation_allsites
export mz, szsz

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
"""
function szsz(psi::MPS, sites::Vector{<:Index}, i::Int, j::Int)
    pi = 2i - 1
    pj = 2j - 1

    if pi > pj
        pi, pj = pj, pi
    end

    C = correlation_matrix(psi, "Sz", "Sz"; sites=pi:2:pj)
    return real(C[1, end])
end

# -----------------------------------------------------------------------
# TruncationParams
# -----------------------------------------------------------------------

"""
    TruncationParams(cutoff, maxdim)

MPS truncation settings forwarded to `ITensors.apply`.

# Fields
- `cutoff  :: Float64`  — singular-value cutoff
- `maxdim  :: Int`      — maximum bond dimension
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

    p = Progress(nsteps; desc="Purification cooling (β=$beta): ")
    for step in 1:nsteps
        psi = apply(gates, psi; cutoff=trunc.cutoff, maxdim=trunc.maxdim)
        normalize!(psi)
        next!(p; showvalues=[(:step, step), (:maxlinkdim, maxlinkdim(psi))])
    end

    return psi
end

# -----------------------------------------------------------------------
# On-site real-time correlator  C(t) = ⟨Sᵢᶻ(t) Sᵢᶻ(0)⟩_β
#
# Kept for backward compatibility and single-site diagnostics.
# For S(q,ω) use realtime_correlation_allsites instead.
# -----------------------------------------------------------------------

"""
    realtime_correlation(psi, sites, i;
                         dt=0.05, tmax=10.0,
                         trunc=TruncationParams(),
                         model=Hamiltonian.Heisenberg,
                         kwargs...)
    -> (times::Vector{Float64}, corrs::Vector{ComplexF64})

Compute C(t) = ⟨Sᵢᶻ(t)Sᵢᶻ(0)⟩_β from the purified state `psi`.

Both the excited state |φ⟩ = Sᵢᶻ|ψ⟩ and the reference state |ψ⟩ are
evolved forward with the same real-time Trotter gates. Correlator is
normalized by Z(β) = ‖psi‖².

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
    ts, C_jt = realtime_correlation_allsites(
        psi, sites, i;
        dt=dt, tmax=tmax, trunc=trunc, model=model, kwargs...
    )

    # C_jt[j, t_idx]: extract the diagonal j = i (probe = source)
    # Since allsites returns rows indexed 1..N over physical sites,
    # row i corresponds to physical spin i.
    return ts, C_jt[i, :]
end

# -----------------------------------------------------------------------
# Full spatial correlator  C(j, t) = ⟨Sⱼᶻ(t) Sᵢ₀ᶻ(0)⟩_β
#
# Fix the source at physical site i0 (center site for S(q,ω)).
# At each time step measure ⟨ψ_t | Sⱼᶻ | φ_t⟩ / Z for ALL probe
# sites j simultaneously using ITensors.expect on the shifted MPS.
#
# Key identity used:
#   ⟨ψ_t| Sⱼᶻ |φ_t⟩ = inner(psi_t', apply(op("Sz", sites[pj]), phi_t, [pj]))
#
# This is O(N) extra work per time step (one operator application per
# physical site), which is negligible compared to the Trotter step itself.
# -----------------------------------------------------------------------

# Helper to make all link indices of an MPS unique (to prevent index collisions when contracting with other MPS)
function _make_unique_links!(psi::MPS)
    M = length(psi)
    for j in 1:(M-1)
        li = commonind(psi[j], psi[j+1])
        if !isnothing(li)
            li_new = sim(li)
            psi[j] = replaceind(psi[j], li, li_new)
            psi[j+1] = replaceind(psi[j+1], li, li_new)
        end
    end
    return psi
end

# Helper to compute transition expectation values ⟨psi1| O_j |psi2⟩ for all sites j
function _transition_expect(psi1::MPS, psi2::MPS, op_name::String)
    M = length(psi1)
    @assert length(psi2) == M

    # 1. Precompute right environments
    R = Vector{ITensor}(undef, M+1)
    R[M+1] = ITensor(1.0)
    for j in M:-1:2
        R[j] = R[j+1] * psi2[j] * dag(psi1[j])
    end

    # 2. Sweep from left to right, building left environments and measuring
    L = ITensor(1.0)
    vals = zeros(ComplexF64, M)

    for j in 1:M
        sj = siteind(psi2, j)
        op_j = op(op_name, sj)
        val_tensor = L * psi2[j] * op_j * dag(prime(psi1[j], sj)) * R[j+1]
        vals[j] = scalar(val_tensor)

        if j < M
            L = L * psi2[j] * dag(psi1[j])
        end
    end

    return vals
end

"""
    realtime_correlation_allsites(psi, sites, i0;
                                   dt=0.05, tmax=10.0,
                                   trunc=TruncationParams(),
                                   model=Hamiltonian.Heisenberg,
                                   kwargs...)
    -> (times::Vector{Float64}, C_jt::Matrix{ComplexF64})

Compute C(j, t) = ⟨Sⱼᶻ(t) Sᵢ₀ᶻ(0)⟩_β for all physical sites j,
with the excitation fixed at the center site i0 = (N+1)÷2.

Returns:
- `times`  : length-T vector of time points
- `C_jt`   : N × T matrix;  C_jt[j, k] = C(j, times[k])

This is the input needed for the spatial + temporal Fourier transforms
that produce S(q,ω). See `SpectralFunction.compute_sqw`.
"""
function realtime_correlation_allsites(
    psi::MPS,
    sites::Vector{<:Index},
    i0::Int;
    dt::Float64=0.05,
    tmax::Float64=10.0,
    trunc::TruncationParams=TruncationParams(),
    model=Hamiltonian.Heisenberg,
    kwargs...
)
    N     = length(sites) ÷ 2
    gates = Hamiltonian.trotter_gates(sites, im * dt; model=model, kwargs...)

    # Z(β) = norm² of the purified state (partition function in the
    # purification picture; equals 1 if psi was normalized after cooling)
    norm_sq = real(inner(psi, psi))

    p0  = 2i0 - 1
    phi = apply(op("Sz", sites[p0]), psi, [p0])
    phi = noprime(phi)
    _make_unique_links!(phi)

    psi_t = copy(psi)

    nsteps = round(Int, tmax / dt)
    times  = [k * dt for k in 0:nsteps]
    C_jt   = zeros(ComplexF64, N, length(times))

    p = Progress(length(times); desc="tDMRG real-time propagation (source $i0): ")
    for (k, _) in enumerate(times)
        # Measure ⟨ψ_t | Sⱼᶻ | φ_t⟩ for every physical site j using optimized O(N) sweep
        vals = _transition_expect(psi_t, phi, "Sz")
        for j in 1:N
            pj = 2j - 1
            C_jt[j, k] = vals[pj] / norm_sq
        end

        # Advance both states by dt (skip on last step to avoid wasted work)
        if k < length(times)
            phi   = apply(gates, phi;   cutoff=trunc.cutoff, maxdim=trunc.maxdim)
            psi_t = apply(gates, psi_t; cutoff=trunc.cutoff, maxdim=trunc.maxdim)
        end
        next!(p; showvalues=[(:step, k), (:maxlinkdim, max(maxlinkdim(phi), maxlinkdim(psi_t)))])
    end

    return times, C_jt
end



end # module Dynamics
