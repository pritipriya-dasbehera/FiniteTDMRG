module ExactDiag

using LinearAlgebra
using FFTW
using ..SpectralFunction

export ed_heisenberg
export ed_site_operator
export ed_szsz, ed_szsz_t, ed_szsz_curve
export ed_gs_szsz_t, ed_gs_szsz_curve
export ed_cjt, ed_cjt_gs, ed_sqw

# -----------------------------------------------------------------------
# No ITensors dependency.  All functions operate on plain Julia matrices.
#
# The Hilbert space is ordered as a tensor product of local spin-1/2 spaces:
#   site 1 ⊗ site 2 ⊗ … ⊗ site N
# with the standard computational basis (Up=|0⟩, Dn=|1⟩).
# -----------------------------------------------------------------------

# Local spin-1/2 matrices (shared constants, not exported)
const _Id = [1.0+0im  0.0+0im;  0.0+0im  1.0+0im]
const _Sx = [0.0+0im  0.5+0im;  0.5+0im  0.0+0im]
const _Sy = [0.0+0im  0.0-0.5im; 0.0+0.5im 0.0+0im]
const _Sz = [0.5+0im  0.0+0im;  0.0+0im -0.5+0im]
const _Sp = [0.0+0im  1.0+0im;  0.0+0im  0.0+0im]
const _Sm = [0.0+0im  0.0+0im;  1.0+0im  0.0+0im]

# -----------------------------------------------------------------------
# Hamiltonian
# -----------------------------------------------------------------------

"""
    ed_heisenberg(N; Jxy=1.0, Jz=1.0, h=0.0)

Diagonalize the XXZ Heisenberg chain on N sites:

    H = Σᵢ [ Jxy(Sᵢˣ Sᵢ₊₁ˣ + Sᵢʸ Sᵢ₊₁ʸ) + Jz Sᵢᶻ Sᵢ₊₁ᶻ ] - h Σᵢ Sᵢᶻ

Returns a NamedTuple with fields:
  evals  :: Vector{Float64}       — eigenvalues, sorted ascending
  evecs  :: Matrix{ComplexF64}    — columns are eigenvectors
  H      :: Matrix{ComplexF64}    — full Hamiltonian matrix
  N      :: Int                   — number of sites
"""
function ed_heisenberg(N::Int; Jxy::Real=1.0, Jz::Real=1.0, h::Real=0.0)

    dim = 2^N
    H   = zeros(ComplexF64, dim, dim)

    for i in 1:(N-1)
        for (op1, op2, coeff) in (
            (_Sx, _Sx, Jxy),
            (_Sy, _Sy, Jxy),
            (_Sz, _Sz, Jz)
        )
            H .+= coeff .* _two_site_operator(N, i, op1, i+1, op2)
        end
    end

    if h != 0.0
        for i in 1:N
            H .-= h .* ed_site_operator(N, i, _Sz)
        end
    end

    F = eigen(H)

    # eigen() does not guarantee sorted eigenvalues for non-symmetric matrices,
    # but H is Hermitian here; sort anyway for safety.
    idx    = sortperm(real.(F.values))
    evals  = real.(F.values[idx])
    evecs  = F.vectors[:, idx]

    return (evals=evals, evecs=evecs, H=H, N=N)
end

# -----------------------------------------------------------------------
# Operator construction
# -----------------------------------------------------------------------

"""
    ed_site_operator(site, op_matrix, ed) -> Matrix{ComplexF64}

Embed local matrix `op_matrix` at `site` in the full 2ᴺ Hilbert space.

# Available local matrices (exported as module constants):
  Ed_Id, Ed_Sx, Ed_Sy, Ed_Sz, Ed_Sp, Ed_Sm

# Example: Sz at site 2 for a 4-site chain
```julia
ed = ed_heisenberg(4)
S2z = ed_site_operator(2, Ed_Sz, ed)
```
"""
function ed_site_operator(N::Int, site::Int, op::Matrix)
    O = 1.0 + 0im
    for s in 1:N
        O = kron(O, s == site ? op : _Id)
    end
    return O
end

# Convenience overload: pass ed instead of N explicitly
ed_site_operator(site::Int, op::Matrix, ed) = ed_site_operator(ed.N, site, op)

# Internal two-site helper (not exported)
function _two_site_operator(N::Int, i::Int, opi::Matrix, j::Int, opj::Matrix)
    O = 1.0 + 0im
    for site in 1:N
        if site == i
            O = kron(O, opi)
        elseif site == j
            O = kron(O, opj)
        else
            O = kron(O, _Id)
        end
    end
    return O
end

# -----------------------------------------------------------------------
# Equal-time thermal correlator  ⟨Sᵢᶻ Sⱼᶻ⟩_β
# -----------------------------------------------------------------------

"""
    ed_szsz(beta, i, j, ed) -> Float64

Thermal expectation value ⟨Sᵢᶻ Sⱼᶻ⟩ at inverse temperature `beta`.
"""
function ed_szsz(beta::Real, i::Int, j::Int, ed)
    Si = ed_site_operator(i, _Sz, ed)
    Sj = ed_site_operator(j, _Sz, ed)
    return _thermal_expectation(Si * Sj, beta, ed)
end

# Internal: Tr[O e^{-βH}] / Z  via diagonal elements in the energy basis
function _thermal_expectation(O::Matrix, beta::Real, ed)
    w     = exp.(-beta .* ed.evals)
    Z     = sum(w)
    V     = ed.evecs
    Odiag = real.(diag(V' * O * V))
    return sum(Odiag .* w) / Z
end

# -----------------------------------------------------------------------
# Dynamic thermal correlator  C(t) = ⟨Sᵢᶻ(t) Sⱼᶻ(0)⟩_β
#
# Computed in the energy eigenbasis:
#
#   C(t) = (1/Z) Σₘₙ e^{-β Eₘ} e^{i(Eₘ-Eₙ)t} ⟨m|Sᵢᶻ|n⟩ ⟨n|Sⱼᶻ|m⟩
# -----------------------------------------------------------------------

"""
    ed_szsz_t(beta, i, j, t, ed) -> ComplexF64

Time-dependent thermal correlator ⟨Sᵢᶻ(t)Sⱼᶻ(0)⟩ at inverse temperature `beta`.
"""
function ed_szsz_t(beta::Real, i::Int, j::Int, t::Real, ed)
    evals = ed.evals
    V     = ed.evecs
    w     = exp.(-beta .* evals)
    Z     = sum(w)

    Si = ed_site_operator(i, _Sz, ed)
    Sj = ed_site_operator(j, _Sz, ed)

    SiE = V' * Si * V
    SjE = V' * Sj * V

    dim = length(evals)
    C   = 0.0 + 0.0im

    for m in 1:dim, n in 1:dim
        C += w[m] * exp(im * (evals[m] - evals[n]) * t) * SiE[m, n] * SjE[n, m]
    end

    return C / Z
end

"""
    ed_szsz_curve(beta, i, j, ed; dt=0.05, tmax=10.0)
    -> (times, corrs)

Full time series of ⟨Sᵢᶻ(t)Sⱼᶻ(0)⟩_β from t=0 to tmax.
"""
function ed_szsz_curve(beta::Real, i::Int, j::Int, ed;
                       dt::Float64=0.05, tmax::Float64=10.0)
    ts = collect(0:dt:tmax)
    Cs = [ed_szsz_t(beta, i, j, t, ed) for t in ts]
    return ts, Cs
end

# -----------------------------------------------------------------------
# Ground-state dynamical correlator  C(t) = ⟨ψ₀|Sᵢᶻ(t)Sᵢᶻ(0)|ψ₀⟩
#
#   C(t) = e^{iE₀t} ⟨ψ₀| Sᵢᶻ  e^{-iHt} Sᵢᶻ |ψ₀⟩
#
# Computed by expanding in the energy basis, multiplying phase factors,
# and transforming back — cost O(4ᴺ) per time step.
# -----------------------------------------------------------------------

"""
    ed_gs_szsz_t(i, t, ed) -> ComplexF64

Ground-state dynamical correlator ⟨ψ₀|Sᵢᶻ(t)Sᵢᶻ(0)|ψ₀⟩.
"""
function ed_gs_szsz_t(i::Int, t::Real, ed)
    evals = ed.evals
    V     = ed.evecs
    gs    = V[:, 1]
    E0    = evals[1]

    Si   = ed_site_operator(i, _Sz, ed)
    phi  = Si * gs

    # Expand |φ⟩ in energy eigenbasis, apply time evolution, transform back
    coeffs   = V' * phi
    coeffs_t = coeffs .* exp.(-im .* evals .* t)
    phi_t    = V * coeffs_t

    return exp(im * E0 * t) * dot(gs, Si * phi_t)
end

"""
    ed_gs_szsz_curve(i, ed; dt=0.05, tmax=10.0)
    -> (times, corrs)

Full time series of the ground-state dynamical correlator.
"""
function ed_gs_szsz_curve(i::Int, ed;
                          dt::Float64=0.05, tmax::Float64=10.0)
    ts = collect(0:dt:tmax)
    Cs = [ed_gs_szsz_t(i, t, ed) for t in ts]
    return ts, Cs
end

# -----------------------------------------------------------------------
# Full spatial correlator matrix  C(j, t) for S(q,ω)
#
# Same center-site convention as tDMRG:
#   source fixed at i0 = (N+1)÷2
#   probe  sweeps  j = 1…N
#
# C(j, t) = ⟨Sⱼᶻ(t) Sᵢ₀ᶻ(0)⟩_β
#
# Computed efficiently by pre-diagonalising once and reusing the
# matrix elements SiE = V' * Sᵢ₀ᶻ * V and SjE[j] = V' * Sⱼᶻ * V.
# Cost: O(4ᴺ) per (j, t) pair — fine for validation on N ≤ 12.
# -----------------------------------------------------------------------

"""
    ed_cjt(beta, ed; dt=0.05, tmax=10.0) -> (times, C_jt)

Compute the full real-space correlator matrix C(j,t) = ⟨Sⱼᶻ(t)Sᵢ₀ᶻ(0)⟩_β
using exact diagonalization. Source is fixed at the center site i0=(N+1)÷2.

# Returns
- `times :: Vector{Float64}`       — T time points
- `C_jt  :: Matrix{ComplexF64}`    — N × T matrix (rows = sites, cols = times)
"""
function ed_cjt(beta::Real, ed;
                dt::Float64=0.05, tmax::Float64=10.0,
                i0::Int = (ed.N + 1) ÷ 2)
    N     = ed.N
    times = collect(0.0:dt:tmax)
    T     = length(times)

    evals = ed.evals
    V     = ed.evecs
    w     = exp.(-beta .* evals)
    Z     = sum(w)
    dim   = length(evals)

    # Pre-compute matrix elements for the source operator Sᵢ₀ᶻ in energy basis
    Si0   = ed_site_operator(i0, _Sz, ed)
    Si0E  = V' * Si0 * V      # dim × dim in energy eigenbasis

    # Pre-compute matrix elements for each probe Sⱼᶻ
    SjE   = [V' * ed_site_operator(j, _Sz, ed) * V for j in 1:N]

    # Pre-compute time-independent amplitude matrices:
    # M[j][m, n] = 1/Z * e^{-β E_m} * ⟨m|Sz_j|n⟩ ⟨n|Sz_i0|m⟩
    M = [Matrix{ComplexF64}(undef, dim, dim) for j in 1:N]
    for j in 1:N
        for m in 1:dim, n in 1:dim
            M[j][m, n] = (w[m] / Z) * SjE[j][m, n] * Si0E[n, m]
        end
    end

    C_jt = zeros(ComplexF64, N, T)

    for (k, t) in enumerate(times)
        # Vector of phases: u_m = e^{-i E_m t}
        u = exp.(-im .* evals .* t)

        for j in 1:N
            # C(j, t) = u' * M_j * u
            C_jt[j, k] = dot(u, M[j] * u)
        end
    end

    return times, C_jt
end

"""
    ed_cjt_gs(ed; dt=0.05, tmax=10.0) -> (times, C_jt)

Compute the ground-state real-space correlation function:
    C(j, t) = ⟨0|Sⱼᶻ(t) Sᵢ₀ᶻ(0)|0⟩
using the fast O(Nt * N * dim) ground-state algorithm from `heis_sqw_obc.jl`.
"""
function ed_cjt_gs(ed; dt::Float64=0.05, tmax::Float64=10.0,
                   i0::Int = (ed.N + 1) ÷ 2)
    N     = ed.N
    times = collect(0.0:dt:tmax)
    T     = length(times)

    evals = ed.evals
    V     = ed.evecs
    gs    = V[:, 1]
    dim   = length(gs)
    E0    = evals[1]

    # |φ⟩ = Sᵢ₀ᶻ|0⟩
    Si0  = ed_site_operator(i0, _Sz, ed)
    phi  = Si0 * gs
    c    = V' * phi  # c[n] = ⟨n|Sᵢ₀ᶻ|0⟩

    # Mrn[j, n] = ⟨n|Sⱼᶻ|0⟩
    Mrn = Matrix{ComplexF64}(undef, N, dim)
    for j in 1:N
        Sj = ed_site_operator(j, _Sz, ed)
        Mrn[j, :] = V' * (Sj * gs)
    end

    # A[j, n] = ⟨0|Sⱼᶻ|n⟩⟨n|Sᵢ₀ᶻ|0⟩ = ⟨n|Sⱼᶻ|0⟩* ⟨n|Sᵢ₀ᶻ|0⟩
    A = conj.(Mrn) .* c'
    dE = evals .- E0

    C_jt = Matrix{ComplexF64}(undef, N, T)
    for (k, t) in enumerate(times)
        phases = exp.(-im .* dE .* t)
        C_jt[:, k] = A * phases
    end

    return times, C_jt
end

"""
    ed_sqw(beta, ed; dt=0.05, tmax=10.0, sigma=nothing, shift=true)
    -> (q_vals, omega_vals, S_qw)

Compute S(q,ω) via exact diagonalization using the center-site convention.
If `beta` is `nothing` or `Inf`, uses the fast ground-state algorithm `ed_cjt_gs`.
"""
function ed_sqw(beta::Union{Real, Nothing}, ed;
                dt::Float64=0.05, tmax::Float64=10.0,
                sigma=nothing, shift::Bool=true,
                i0::Int = (ed.N + 1) ÷ 2)
    times, C_jt = (isnothing(beta) || beta == Inf) ?
        ed_cjt_gs(ed; dt=dt, tmax=tmax, i0=i0) :
        ed_cjt(beta, ed; dt=dt, tmax=tmax, i0=i0)
    return SpectralFunction.compute_sqw(C_jt, times, i0; sigma=sigma, shift=shift)
end

end # module ExactDiag
