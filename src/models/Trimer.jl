module Trimer

using ITensors
using ITensorMPS

export build_mpo, bond_hamiltonian

# ======================================================================
# 1. Doubled-Chain / Purification Layout
# ======================================================================
"""
    build_mpo(sites, N; J1=1.0, J2=1.0, h=0.0, periodic=false)

Build the Trimer MPO on the doubled-chain `sites`.
Only physical sites (odd indices 1,3,5,…) carry Hamiltonian terms.
Ancilla sites are spectators. Here `N` is the number of trimers
(3N physical sites, mapped to a vector of 6N total sites).
"""
function build_mpo(
    sites::Vector{<:Index}, N::Int;
    J1::Union{Real, Tuple{Real,Real,Real}} = 1.0,
    J2::Union{Real, Tuple{Real,Real,Real}} = 1.0,
    h::Union{Real, Tuple{Real,Real,Real}}  = 0.0,
    periodic::Bool = false
)
    L = 3N
    @assert length(sites) >= 2L
    os = OpSum()

    J1x, J1y, J1z = J1 isa Tuple ? J1 : (J1, J1, J1)
    J2x, J2y, J2z = J2 isa Tuple ? J2 : (J2, J2, J2)
    hx,  hy,  hz  = h  isa Tuple ? h  : (0.0, 0.0, h)

    for n in 1:N
        # Intra-trimer bond 1: (3n-2, 3n-1) -> map to doubled chain
        p_i, p_j = 3n-2, 3n-1
        d_i, d_j = 2p_i - 1, 2p_j - 1
        if J1x != 0; os += J1x, "Sx", d_i, "Sx", d_j; end
        if J1y != 0; os += J1y, "Sy", d_i, "Sy", d_j; end
        if J1z != 0; os += J1z, "Sz", d_i, "Sz", d_j; end

        # Intra-trimer bond 2: (3n-1, 3n) -> map to doubled chain
        p_i, p_j = 3n-1, 3n
        d_i, d_j = 2p_i - 1, 2p_j - 1
        if J1x != 0; os += J1x, "Sx", d_i, "Sx", d_j; end
        if J1y != 0; os += J1y, "Sy", d_i, "Sy", d_j; end
        if J1z != 0; os += J1z, "Sz", d_i, "Sz", d_j; end

        # Inter-trimer bond: (3n, 3n+1) -> map to doubled chain
        if n != N || periodic
            p_i = 3n
            p_j = (n != N ? 3n+1 : 1)
            d_i, d_j = 2p_i - 1, 2p_j - 1
            if J2x != 0; os += J2x, "Sx", d_i, "Sx", d_j; end
            if J2y != 0; os += J2y, "Sy", d_i, "Sy", d_j; end
            if J2z != 0; os += J2z, "Sz", d_i, "Sz", d_j; end
        end
    end

    for p_i in 1:L
        d_i = 2p_i - 1
        if hx != 0; os += -hx, "Sx", d_i; end
        if hy != 0; os += -hy, "Sy", d_i; end
        if hz != 0; os += -hz, "Sz", d_i; end
    end

    return MPO(os, sites)
end

# ======================================================================
# 2. Bond Hamiltonian (For local gate time-evolution)
# ======================================================================
"""
    bond_hamiltonian(s1, s2, i, L; J1=1.0, J2=1.0, h=0.0) -> ITensor

Two-site Hamiltonian for the bond between physical sites `i` and `i+1`.
`s1`, `s2` are the ITensor site indices for those two physical sites.
"""
function bond_hamiltonian(
    s1, s2, i::Int, L::Int;
    J1::Union{Real, Tuple{Real,Real,Real}} = 1.0,
    J2::Union{Real, Tuple{Real,Real,Real}} = 1.0,
    h::Union{Real, Tuple{Real,Real,Real}}  = 0.0
)
    J1x, J1y, J1z = J1 isa Tuple ? J1 : (J1, J1, J1)
    J2x, J2y, J2z = J2 isa Tuple ? J2 : (J2, J2, J2)
    hx,  hy,  hz  = h  isa Tuple ? h  : (0.0, 0.0, h)

    # Trimer sequence repeats: J1, J1, J2, J1, J1, J2...
    is_J2 = (i % 3 == 0)
    Jx, Jy, Jz = is_J2 ? (J2x, J2y, J2z) : (J1x, J1y, J1z)

    # Boundary-aware field weights so Σ_bonds w(i) = 1 for every site
    w1 = (i == 1)     ? 1.0 : 0.5
    w2 = (i == L - 1) ? 1.0 : 0.5

    # Base exchange interactions
    hj = (
        Jx * op("Sx", s1) * op("Sx", s2) +
        Jy * op("Sy", s1) * op("Sy", s2) +
        Jz * op("Sz", s1) * op("Sz", s2)
    )

    # Apply symmetric field splittings using the Identity operator on non-acted sites
    if hx != 0.0
        hj -= hx * w1 * op("Sx", s1) * op("Id", s2)
        hj -= hx * w2 * op("Id", s1) * op("Sx", s2)
    end
    if hy != 0.0
        hj -= hy * w1 * op("Sy", s1) * op("Id", s2)
        hj -= hy * w2 * op("Id", s1) * op("Sy", s2)
    end
    if hz != 0.0
        hj -= hz * w1 * op("Sz", s1) * op("Id", s2)
        hj -= hz * w2 * op("Id", s1) * op("Sz", s2)
    end

    return hj
end

end # module Trimer
