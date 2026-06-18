module Heisenberg

using ITensors
using ITensorMPS

# export bond_hamiltonian, build_mpo

# -----------------------------------------------------------------------
# Heisenberg model on the physical sites of the doubled chain
#
#   H = Σᵢ Sᵢ·Sᵢ₊₁  -  h Σᵢ Sᵢᶻ
#
# In the purification layout (P₁,A₁,P₂,A₂,…) physical site i maps to
# doubled-chain index 2i-1.  The ancilla sites carry no Hamiltonian terms.
#
# Parameters
# ----------
# h   : longitudinal field on physical sites
# Jxy : XY coupling  (default 1.0)
# Jz  : Ising coupling (default 1.0, isotropic Heisenberg)
# -----------------------------------------------------------------------

"""
    build_mpo(sites; h=0.0, Jxy=1.0, Jz=1.0) -> MPO

Build the Heisenberg MPO on the doubled-chain `sites`.
Only physical sites (odd indices 1,3,5,…) carry Hamiltonian terms.
Ancilla sites are spectators.
"""
function build_mpo(sites::Vector{<:Index}; h::Real=0.0, Jxy::Real=1.0, Jz::Real=1.0)
    @assert iseven(length(sites))
    N = length(sites) ÷ 2

    ampo = OpSum()

    # Exchange terms between consecutive physical sites
    for i in 1:(N-1)
        j1 = 2i - 1   # physical site i   in doubled chain
        j2 = 2i + 1   # physical site i+1 in doubled chain

        ampo +=  Jz,        "Sz", j1, "Sz", j2
        ampo +=  Jxy * 0.5, "S+", j1, "S-", j2
        ampo +=  Jxy * 0.5, "S-", j1, "S+", j2
    end

    # Zeeman field on physical sites only
    if h != 0.0
        for i in 1:N
            ampo += -h, "Sz", 2i - 1
        end
    end

    return MPO(ampo, sites)
end

"""
    bond_hamiltonian(s1, s2, i, N; h=0.0, Jxy=1.0, Jz=1.0) -> ITensor

Two-site Hamiltonian for the bond between physical sites i and i+1.
`s1`, `s2` are the ITensor site indices for those two physical sites.

The field term is split symmetrically across the bond, with full weight
on the boundary sites so that summing all bonds recovers the full H:

  boundary bond (i=1 or i=N-1): field weight = 1.0 on the boundary site
                                               0.5 on the interior site
  interior bonds               : field weight = 0.5 on each site
"""
function bond_hamiltonian(
    s1, s2, i::Int, N::Int;
    h::Real=0.0, Jxy::Real=1.0, Jz::Real=1.0
)
    # Boundary-aware field weights so Σ_bonds w(i) = 1 for every site
    w1 = (i == 1)     ? 1.0 : 0.5
    w2 = (i == N - 1) ? 1.0 : 0.5

    hj = (
          Jz  * op("Sz", s1) * op("Sz", s2)
        + Jxy * 0.5 * op("S+", s1) * op("S-", s2)
        + Jxy * 0.5 * op("S-", s1) * op("S+", s2)
        - h * w1 * op("Sz", s1) * op("Id", s2)
        - h * w2 * op("Id", s1) * op("Sz", s2)
    )

    return hj
end



end # module Heisenberg
