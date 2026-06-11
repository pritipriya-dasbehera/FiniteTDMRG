module ExactDiag

using LinearAlgebra

export ed_heisenberg
export ed_site_operator, ed_szsz
export ed_szsz_t, ed_szsz_curve
export ed_gs_szsz_t, ed_gs_szsz_curve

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
            H .-= h .* _one_site_operator(N, i, _Sz)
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
# Operator construction helpers (internal)
# -----------------------------------------------------------------------

# Place a single local operator at site i in the full Hilbert space
function _one_site_operator(N::Int, i::Int, op::Matrix)
    O = 1.0 + 0im
    for site in 1:N
        O = kron(O, site == i ? op : _Id)
    end
    return O
end

# Place a two-site operator at sites i and j (not necessarily adjacent)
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
# General site operator (exported)
# -----------------------------------------------------------------------

"""
    ed_site_operator(site, op_matrix, ed) -> Matrix{ComplexF64}

Embed local matrix `op_matrix` at `site` in the full 2ᴺ Hilbert space.

# Available local matrices (not exported, access as ExactDiag._Sz etc.):
  _Id, _Sx, _Sy, _Sz, _Sp, _Sm

# Example: Sz at site 2 for a 4-site chain
```julia
ed = ed_heisenberg(4)
S2z = ed_site_operator(2, ExactDiag._Sz, ed)
```
"""
function ed_site_operator(site::Int, op_matrix::Matrix, ed)
    return _one_site_operator(ed.N, site, op_matrix)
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

end # module ExactDiag
