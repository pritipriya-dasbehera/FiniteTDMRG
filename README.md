/src:
  /models: contains the model specific details
    Heisenberg.jl: build_mpo(...) and bond_hamiltonian(...)
  Hamiltonian.jl: uses the bond_hamiltonian(...) to create trotter_gates(...)
  PurifiedState.jl: creates the doubled hilbert space and the beta=0 state of singlets
  Dynamics.jl: defines the observables and prepares the thermal state, realtime correlation matrix
  ExactDiag.jl: defines the methods for computing the results of exact diagonalisation.
  SpectralFunctions.jl: defines the methods to fourer transform into S(q,omega)
  
/scripts:
  plot_thermal_curve.jl: thermalise by evolving beta=0 to finite beta and check energy/magnetisation etc and compare with ED
  plot_gs_dynamics.jl: zero temperature finite temp correlations and compare with ED
  plot_finiteT_dynamics.jl: finite temperature finite time correlations and compare with ED
  plot_str: plot S(r,t) before fourier transform and compare with ED
  plot_sqw: plot S(q,w) and compare with ED
  plot_sqw2: plot S(q,w), No ED
  
## How to use?
julia
]activate .
include("scripts/plot_thermal_curve.jl")
