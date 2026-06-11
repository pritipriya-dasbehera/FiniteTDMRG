module PurifiedState

using ITensors
using ITensorMPS

export doubled_sites, singlet_gate, beta0_state

# -----------------------------------------------------------------------
# Doubled Hilbert space
#
# Physical and ancilla sites are interleaved:
#   (P₁, A₁, P₂, A₂, ..., Pₙ, Aₙ)
#
# Physical site for spin i lives at MPS index 2i-1.
# Ancilla site  for spin i lives at MPS index 2i.
# -----------------------------------------------------------------------

"""
    doubled_sites(N; conserve_qns=false) -> Vector{Index}

Return 2N site indices for the purification of an N-spin system.
Physical and ancilla sites are interleaved: (P₁,A₁, P₂,A₂, …, Pₙ,Aₙ).
"""
function doubled_sites(N::Int; conserve_qns::Bool=false)
    return siteinds("S=1/2", 2N; conserve_qns=conserve_qns)
end

# -----------------------------------------------------------------------
# Singlet gate
#
# Maps the product state |↑,↓⟩ on a (physical, ancilla) pair to the
# maximally entangled singlet:
#
#   |s⟩ = (|↑↓⟩ - |↓↑⟩) / √2
#
# This is applied once per pair to build the β=0 purified state, which
# represents the infinite-temperature density matrix ρ = I/2ᴺ.
# -----------------------------------------------------------------------

"""
    singlet_gate(s1, s2) -> ITensor

Two-site gate that rotates |↑,↓⟩ → (|↑↓⟩ - |↓↑⟩)/√2.
Basis convention for "S=1/2": state 1 = Up, state 2 = Dn.
"""
function singlet_gate(s1::Index, s2::Index)
    s1p = prime(s1)
    s2p = prime(s2)

    G = ITensor(s1p, s2p, s1, s2)

    G[s1p => 1, s2p => 2, s1 => 1, s2 => 2] =  1 / sqrt(2)
    G[s1p => 2, s2p => 1, s1 => 1, s2 => 2] = -1 / sqrt(2)

    return G
end

# -----------------------------------------------------------------------
# β = 0 purified state
#
# Start from the product state |↑↓↑↓…⟩ on the doubled chain, then
# entangle each (Pᵢ, Aᵢ) pair into a singlet via singlet_gate.
# The resulting MPS represents ρ(β=0) = I/2ᴺ in the purification picture.
# -----------------------------------------------------------------------

"""
    beta0_state(sites; cutoff=1e-15, maxdim=2) -> MPS

Construct the β=0 (infinite-temperature) purified state on `sites`.
`sites` must have even length, as returned by `doubled_sites`.
"""
function beta0_state(sites::Vector{<:Index}; cutoff::Float64=1e-15, maxdim::Int=2)
    @assert iseven(length(sites)) "sites must have even length (interleaved physical/ancilla)"

    N = length(sites) ÷ 2

    # Product state |↑↓↑↓…⟩ on the full doubled chain
    states = [isodd(n) ? "Up" : "Dn" for n in 1:length(sites)]
    psi = MPS(sites, states)

    # Apply one singlet gate per (Pᵢ, Aᵢ) pair
    gates = [singlet_gate(sites[2i-1], sites[2i]) for i in 1:N]

    psi = apply(gates, psi; cutoff=cutoff, maxdim=maxdim)
    normalize!(psi)

    return psi
end

end # module PurifiedState
