module Hamiltonian

using ITensors
using ITensorMPS

# -----------------------------------------------------------------------
# Model submodules
#
# Each submodule must export:
#   bond_hamiltonian(s1, s2, i, N; kwargs...) -> ITensor
#   build_mpo(sites; kwargs...)               -> MPO
#
# To add a new model:
#   1. Create src/models/MyModel.jl implementing the interface above.
#   2. Add `include` + `using .MyModel` below.
#   3. At call sites, select the model via keyword: model=Hamiltonian.XXZ
# -----------------------------------------------------------------------

include("models/Heisenberg.jl")
# include("models/XXZ.jl")      # uncomment when implemented
# include("models/Hubbard.jl")  # uncomment when implemented

using .Heisenberg

export trotter_gates

# -----------------------------------------------------------------------
# Unified second-order Suzuki-Trotter gate builder
#
# Works for both imaginary and real time evolution:
#
#   Imaginary time (cooling):   pass delta::Real        e.g. delta = tau
#     gate = exp(-delta * hj)   with the ½–1–½ Trotter pattern
#     caller does:  normalize!(psi) after each apply
#
#   Real time (dynamics):       pass delta::Complex     e.g. delta = im*dt
#     gate = exp(-delta * hj)   same pattern, complex exponential
#
# The second-order (Strang) splitting for a chain is:
#   U(δ) = [odd bonds, δ/2] · [even bonds, δ] · [odd bonds, δ/2]
#
# Parameters
# ----------
# sites   : full doubled-chain site indices
# delta   : time step; Real → imaginary time, Complex → real time
# N_phys  : number of physical spins (length(sites) ÷ 2 if omitted)
# model   : submodule supplying bond_hamiltonian (default: Heisenberg)
# kwargs  : forwarded verbatim to bond_hamiltonian (h, Jxy, Jz, …)
# -----------------------------------------------------------------------

"""
    trotter_gates(sites, delta; model=Heisenberg, kwargs...) -> Vector{ITensor}

Build second-order Suzuki-Trotter gates for the doubled-chain `sites`.

- `delta::Real`    → imaginary-time gates  exp(-delta * hⱼ)
- `delta::Complex` → real-time gates       exp(-delta * hⱼ)

`kwargs` are forwarded to `model.bond_hamiltonian` (e.g. `h=0.5`, `Jz=2.0`).

# Example
```julia
# Imaginary time, τ = 0.05
gates_im = trotter_gates(sites, 0.05; h=0.0)

# Real time, dt = 0.05
gates_re = trotter_gates(sites, im*0.05; h=0.0)
```
"""
function trotter_gates(
    sites::Vector{<:Index},
    delta::Number;
    model=Heisenberg,
    kwargs...
)
    @assert iseven(length(sites))
    N = length(sites) ÷ 2   # number of physical spins

    gates = ITensor[]

    # Helper: append exp(-coeff * hⱼ) for bond i
    function push_gate!(i::Int, coeff::Number)
        p1 = 2i - 1
        p2 = 2i + 1
        hj = model.bond_hamiltonian(sites[p1], sites[p2], i, N; kwargs...)
        push!(gates, exp(-coeff * hj))
    end

    # ── second-order Strang splitting ──────────────────────────────
    # Odd bonds at half step
    for i in 1:2:(N-1)
        push_gate!(i, delta / 2)
    end

    # Even bonds at full step
    for i in 2:2:(N-1)
        push_gate!(i, delta)
    end

    # Odd bonds at half step again
    for i in 1:2:(N-1)
        push_gate!(i, delta / 2)
    end

    return gates
end

end # module Hamiltonian
