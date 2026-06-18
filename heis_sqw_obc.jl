# =============================================================================
# heis_sqw_obc.jl
#
# Dynamical spin structure factor S(k,ω) of the spin-1/2 AFM Heisenberg
# chain under Open Boundary Conditions (OBC) via Exact Diagonalization (ED).
#
# This codebase is structured to be fully compatible with DMRG datasets:
#   C(j, t) = ⟨0|S^z_j(t) S^z_{j_0}(0)|0⟩
# where j_0 is a central reference site.
#
# =============================================================================
# PHYSICS EXPLANATION & METHODOLOGY
# =============================================================================
# 1. Why Periodic Boundary Conditions (PBC) plane waves fail under OBC:
#    - Under PBC, the system is translationally invariant. The eigenstates are
#      momentum eigenstates (plane waves e^{ikr}), and the spatial correlation
#      C(i, j, t) depends only on the relative distance r = i - j. Thus, a
#      standard DFT using plane waves e^{-iqr} is used.
#    - Under OBC, translational symmetry is broken. Boundary conditions force the
#      eigenmodes to vanish at the boundaries. The natural excitation basis is
#      standing waves (sine waves) rather than plane waves:
#          ϕ_n(j) = sqrt(2 / (N+1)) * sin(k_n * (j + 1))
#      where k_n = π * n / (N + 1), for n = 1, ..., N and site index j = 0, ..., N-1.
#
# 2. The Center-Site Correlator & Positivity Diagnostics:
#    - A standard tDMRG calculation typically computes the cross-correlation
#      C(j, t) = ⟨0|S^z_j(t) S^z_{j_0}(0)|0⟩ relative to a fixed center site j_0.
#    - Spatially transforming C(j, t) yields the momentum-space correlator:
#          C(k_n, t) = ⟨0|S^z_{k_n}(t) S^z_{j_0}(0)|0⟩
#    - Because this is a CROSS-correlation between a standing-wave operator S^z_{k_n}
#      and a single-site operator S^z_{j_0}, its spectral weight in the Lehmann
#      representation is:
#          W_m = ⟨0|S^z_{k_n}|m⟩ ⟨m|S^z_{j_0}|0⟩
#    - For a symmetric ground state, the local transition amplitude ⟨0|S^z_j|m⟩ has
#      the same parity symmetry as the mode.
#      - Even n (antisymmetric modes) have a node at the center site j_0. Thus,
#        ⟨m|S^z_{j_0}|0⟩ = 0, meaning even-n modes are silent and carry zero weight.
#      - Odd n (symmetric modes) have a non-zero amplitude at the center site j_0,
#        but the sign of the amplitude oscillates:
#            sin(k_n * j_0) = sin(n * π / 2) = +1, 0, -1, 0, +1, 0, -1, ...
#        Consequently, the cross-correlation spectral weight W_m changes sign
#        depending on n. For n = 3, 7, 11, ..., it is negative, which produces
#        massive negative peaks in the raw frequency transform!
#    - To obtain a physically meaningful, positive spectral function from DMRG-style
#      center-site data, we define the corrected spectral function:
#          S_corrected(k_n, ω) = sign(sin(k_n * j_0)) * S_cross(k_n, ω)
#      This script implements both the corrected center-site cross-correlation
#      route (Route B) and the true auto-correlation route (Route A, where we
#      compute ⟨0|S^z_{k_n}(t) S^z_{k_n}(0)|0⟩ directly, which is mathematically
#      guaranteed to be positive).
#
# References:
#   - S. R. White and A. E. Feiguin, Phys. Rev. B 69, 104430 (2004) (tDMRG).
#   - P. E. Dargel et al., Phys. Rev. B 83, 214409 (2011) (OBC spectral functions).
# =============================================================================

using LinearAlgebra
using SparseArrays
using CairoMakie

# ─────────────────────────────────────────────────────────────────────────────
# 1. HAMILTONIAN CONSTRUCTION & LOCAL OPERATORS
# ─────────────────────────────────────────────────────────────────────────────

"""
    heisenberg_hamiltonian_OBC(N, J) -> SparseMatrixCSC{Float64,Int}

Build the spin-1/2 Heisenberg chain Hamiltonian with Open Boundary Conditions (OBC):
    H = J ∑_{j=1}^{N-1} [ S^z_j S^z_{j+1} + 1/2 (S^+_j S^-_{j+1} + h.c.) ]
using the full 2^N dimensional computational basis.
"""
function heisenberg_hamiltonian_OBC(N::Int, J::Float64)
    dim  = 1 << N
    rows = Int[]
    cols = Int[]
    vals = Float64[]
    diag = zeros(Float64, dim)

    for s in 0:(dim - 1)
        # Nearest-neighbour bonds: (0,1), (1,2), ..., (N-2,N-1) in 0-based indexing
        for i in 0:(N - 2)
            j = i + 1

            si = (s >> i) & 1   # 1 = spin-up (↑), 0 = spin-down (↓)
            sj = (s >> j) & 1

            # Diagonal part: J * S^z_i * S^z_j
            diag[s + 1] += J * (si - 0.5) * (sj - 0.5)

            # Off-diagonal part: J/2 * (S^+_i S^-_j + S^-_i S^+_j)
            if si != sj
                s_new = s ⊻ (1 << i) ⊻ (1 << j) # Flip both bits
                push!(rows, s_new + 1)
                push!(cols, s + 1)
                push!(vals, 0.5 * J)
            end
        end
    end

    # Insert diagonal elements
    for s in 0:(dim - 1)
        push!(rows, s + 1)
        push!(cols, s + 1)
        push!(vals, diag[s + 1])
    end

    return sparse(rows, cols, vals, dim, dim)
end

"""
    sz_local_diag(N, site) -> Vector{Float64}

Return the diagonal of the S^z operator at a specific 0-based site.
The eigenvalue for configuration s is (bit_site(s) - 0.5).
"""
function sz_local_diag(N::Int, site::Int)
    dim = 1 << N
    d   = Vector{Float64}(undef, dim)
    for s in 0:(dim - 1)
        d[s + 1] = ((s >> site) & 1) - 0.5
    end
    return d
end

# ─────────────────────────────────────────────────────────────────────────────
# 2. REAL-SPACE & MOMENTUM-SPACE CORRELATOR GENERATION
# ─────────────────────────────────────────────────────────────────────────────

"""
    compute_correlator_center(N, J, t_grid; j0) -> Matrix{ComplexF64}

Compute the real-space, real-time cross-correlation function:
    C(j, t) = ⟨0|S^z_j(t) S^z_{j_0}(0)|0⟩
using the Exact Diagonalization (ED) eigenbasis.

Arguments:
- N::Int : Chain length
- J::Float64 : Exchange coupling constant
- t_grid::Vector{Float64} : Discrete time grid points
- j0::Int : 1-based index of the center reference site (defaults to div(N+1, 2))

Returns:
- Cit::Matrix{ComplexF64} of shape (N × Nt) where Cit[j, it] is the correlation
  at physical site j (1-based) and time step it.
"""
function compute_correlator_center(
    N::Int,
    J::Float64,
    t_grid::Vector{Float64};
    j0::Int = div(N + 1, 2)
)
    println("Generating center-site correlation for N = $N (j0 = $j0)...")
    H = heisenberg_hamiltonian_OBC(N, J)
    
    # Dense diagonalization
    F = eigen(Matrix(H))
    energies = F.values
    eigvecs  = real.(F.vectors) # H is real symmetric
    
    E0 = energies[1]
    ψ0 = eigvecs[:, 1]
    dim = length(ψ0)
    
    # Target state |φ⟩ = S^z_{j0} |0⟩ (note: sz_local_diag expects 0-based site)
    sz_j0 = sz_local_diag(N, j0 - 1)
    φ = sz_j0 .* ψ0
    
    # Overlap coefficients c[n] = ⟨n|φ⟩
    c = eigvecs' * φ
    
    # Mrn[j, n] = ⟨0|S^z_j|n⟩ where j is the 1-based site index
    Mrn = Matrix{Float64}(undef, N, dim)
    for j in 1:N
        sz_j = sz_local_diag(N, j - 1)
        Mrn[j, :] = eigvecs' * (ψ0 .* sz_j)
    end
    
    # Combined amplitudes A[j, n] = Mrn[j, n] * c[n]
    A = Mrn .* c'
    
    # C(j, t) = ∑_n A[j, n] * exp(-i * ΔE_n * t)
    dE = energies .- E0
    Nt = length(t_grid)
    Cit = Matrix{ComplexF64}(undef, N, Nt)
    for (it, t) in enumerate(t_grid)
        phases = cis.(-dE .* t) # cis(x) = exp(i*x)
        Cit[:, it] = A * phases
    end
    
    return Cit
end

"""
    compute_correlator_auto(N, J, t_grid) -> Matrix{ComplexF64}

Compute the true momentum-space auto-correlation function:
    C_auto(k_n, t) = ⟨0|S^z_{k_n}(t) S^z_{k_n}(0)|0⟩
directly in the ED eigenbasis. Since this is an auto-correlation, its temporal
Fourier transform is mathematically guaranteed to be positive.

Returns:
- Ckt_auto::Matrix{ComplexF64} of shape (N × Nt) where row n corresponds to k_n.
"""
function compute_correlator_auto(N::Int, J::Float64, t_grid::Vector{Float64})
    println("Generating true momentum-space auto-correlations for N = $N...")
    H = heisenberg_hamiltonian_OBC(N, J)
    F = eigen(Matrix(H))
    energies = F.values
    eigvecs  = real.(F.vectors)
    
    E0 = energies[1]
    ψ0 = eigvecs[:, 1]
    dim = length(ψ0)
    Nt = length(t_grid)
    
    Ckt_auto = Matrix{ComplexF64}(undef, N, Nt)
    pre = sqrt(2.0 / (N + 1))
    dE = energies .- E0
    
    for n in 1:N
        k_n = π * n / (N + 1)
        # Construct standing-wave operator diagonal
        sz_k = zeros(Float64, dim)
        for j in 1:N
            sz_k .+= pre * sin(k_n * j) .* sz_local_diag(N, j - 1)
        end
        
        # State |φ_k⟩ = S^z_{k_n} |0⟩
        φ_k = sz_k .* ψ0
        
        # Matrix elements ⟨m|S^z_{k_n}|0⟩
        m_elems = eigvecs' * φ_k
        weights = abs2.(m_elems)
        
        # C_auto(k_n, t) = ∑_m |⟨m|S^z_{k_n}|0⟩|^2 * exp(-i * ΔE_m * t)
        for (it, t) in enumerate(t_grid)
            phases = cis.(-dE .* t)
            Ckt_auto[n, it] = sum(weights .* phases)
        end
    end
    
    return Ckt_auto
end

# ─────────────────────────────────────────────────────────────────────────────
# 3. SPATIAL SINE TRANSFORM (OBC SINE-TRANSFORM CONVENTION)
# ─────────────────────────────────────────────────────────────────────────────

"""
    sine_transform_OBC(Cit, N) -> Matrix{ComplexF64}

Perform the standing-wave spatial sine transform:
    C(k_n, t) = sqrt(2 / (N + 1)) ∑_{j=0}^{N-1} sin(k_n * (j + 1)) C(j, t)
where Cit is of shape (N × Nt) representing C(j, t) with 1-based site index j.

Returns:
- Ckt::Matrix{ComplexF64} of shape (N × Nt) where row n corresponds to quasi-momentum
  k_n = π * n / (N + 1), for n = 1, ..., N.
"""
function sine_transform_OBC(Cit::Matrix{ComplexF64}, N::Int)
    Nt = size(Cit, 2)
    Ckt = Matrix{ComplexF64}(undef, N, Nt)
    pre = sqrt(2.0 / (N + 1))
    
    for n in 1:N
        k_n = π * n / (N + 1)
        # Standing-wave mode vector of length N
        phi = [pre * sin(k_n * j) for j in 1:N]
        # Transform real-space rows to momentum space:
        # Ckt[n, :] = ∑_j phi[j] * Cit[j, :] (using transpose to avoid conjugation)
        Ckt[n, :] = transpose(phi) * Cit
    end
    return Ckt
end

# ─────────────────────────────────────────────────────────────────────────────
# 4. FREQUENCY TRANSFORM (TEMPORAL INTEGRAL)
# ─────────────────────────────────────────────────────────────────────────────

"""
    frequency_transform(Ckt, t_grid, omegas, η; window_type, gaussian_sigma) -> Matrix{Float64}

Perform the temporal Fourier transform:
    S(k, ω) = 1/π Re ∫_0^∞ e^{(iω - η)t} W(t) C(k, t) dt
using trapezoidal integration over a discrete time grid.

Arguments:
- Ckt::Matrix{ComplexF64} : Momentum-space correlator (N × Nt)
- t_grid::Vector{Float64} : Time grid points
- omegas::Vector{Float64} : Frequency grid points
- η::Float64 : Lorentzian broadening parameter (exponential decay factor)
- window_type::Symbol : Choice of window function: `:none` (only e^{-η t}),
                        `:hann` (Hann window), or `:gaussian` (Gaussian window).
- gaussian_sigma::Float64 : Width parameter for the Gaussian window.

Returns:
- Skw::Matrix{Float64} of shape (nω × N) containing S(k_n, ω).
"""
function frequency_transform(
    Ckt::Matrix{ComplexF64},
    t_grid::Vector{Float64},
    omegas::Vector{Float64},
    η::Float64;
    window_type::Symbol = :none,
    gaussian_sigma::Float64 = t_grid[end] / 3.0
)
    nomega = length(omegas)
    N, Nt = size(Ckt)
    dt = t_grid[2] - t_grid[1]
    Tmax = t_grid[end]
    
    Skw = zeros(Float64, nomega, N)
    
    # Initialize integration weights (trapezoidal rule)
    weights = ones(Float64, Nt)
    weights[1] = 0.5
    weights[end] = 0.5
    
    # Apply selected window function
    for it in 1:Nt
        t = t_grid[it]
        if window_type == :hann
            weights[it] *= cos(π * t / (2.0 * Tmax))^2
        elseif window_type == :gaussian
            weights[it] *= exp(-t^2 / (2.0 * gaussian_sigma^2))
        elseif window_type == :none
            # No additional windowing
        else
            error("Unknown window_type: $window_type. Choose :none, :hann, or :gaussian.")
        end
    end
    
    # Integrate over time for each frequency ω and mode index n
    for (iω, ω) in enumerate(omegas)
        # Decay and Fourier oscillation kernel: W(t) * e^{(iω - η)t}
        kernel = weights .* cis.(ω .* t_grid) .* exp.(-η .* t_grid)
        
        for n in 1:N
            # Sum using elementwise multiplication (sum(a .* b)) to avoid adjoint conjugation
            val = sum(kernel .* Ckt[n, :])
            Skw[iω, n] = (dt / π) * real(val)
        end
    end
    
    return Skw
end

# ─────────────────────────────────────────────────────────────────────────────
# 5. DIAGNOSTICS & VERIFICATION
# ─────────────────────────────────────────────────────────────────────────────

"""
    run_diagnostics(Skw, name)

Verify the positivity of the spectral function and print descriptive statistics.
"""
function run_diagnostics(Skw::Matrix{Float64}, name::String)
    min_val, max_val = extrema(Skw)
    negative_pixels = count(x -> x < 0.0, Skw)
    total_pixels = length(Skw)
    neg_fraction = negative_pixels / total_pixels
    
    largest_neg_excursion = min_val < 0.0 ? min_val : 0.0
    
    println("-"^60)
    println("Positivity Diagnostics for: $name")
    println("-"^60)
    println("  Max value:                    $(round(max_val, digits=6))")
    println("  Min value:                    $(round(min_val, digits=6))")
    println("  Negative pixels fraction:     $(round(100 * neg_fraction, digits=3)) %")
    println("  Largest negative excursion:   $(round(largest_neg_excursion, digits=6))")
    println("-"^60)
end

# ─────────────────────────────────────────────────────────────────────────────
# 6. PLOTTING
# ─────────────────────────────────────────────────────────────────────────────

"""
    plot_results(ks, omegas, S_auto, S_cross_raw, S_cross_corr, N, J, η, filename)

Produce a multi-panel figure showing the true auto-correlation spectrum, the raw
center-site cross-correlation spectrum (with its oscillating sign), and the
corrected center-site spectrum, alongside slices at mode n = 3.
"""
function plot_results(
    ks::Vector{Float64},
    omegas::Vector{Float64},
    S_auto::Matrix{Float64},
    S_cross_raw::Matrix{Float64},
    S_cross_corr::Matrix{Float64},
    N::Int,
    J::Float64,
    η::Float64,
    filename::String
)
    # To create a strictly uniform grid for heatmap interpolation and to avoid
    # a wider pixel at k=π (due to the gap between k_N and 2π-k_N), we insert
    # the boundary points k = 0, k = π, and k = 2π with zero spectral weight.
    # The spacing is now exactly Δk = π / (N+1) everywhere.
    ks_full = vcat(0.0, ks, π, 2π .- reverse(ks), 2π)
    
    # Pad the matrices with columns of zeros at k = 0, k = π, and k = 2π
    nomega = length(omegas)
    z_col = zeros(Float64, nomega, 1)
    S_auto_full = hcat(z_col, S_auto, z_col, reverse(S_auto, dims=2), z_col)
    S_cross_raw_full = hcat(z_col, S_cross_raw, z_col, reverse(S_cross_raw, dims=2), z_col)
    S_cross_corr_full = hcat(z_col, S_cross_corr, z_col, reverse(S_cross_corr, dims=2), z_col)

    # Exact analytic boundaries of the 2-spinon continuum (full BZ dispersion)
    # Lower edge (des Cloizeaux–Pearson): ω_L(k) = (π J / 2) |sin k|
    # Upper edge: ω_U(k) = π J |sin(k / 2)|
    k_dense = collect(LinRange(0.0, 2π, 400))
    ω_lower = @. (π * J / 2) * abs(sin(k_dense))
    ω_upper = @. π * J * abs(sin(k_dense / 2))
    
    fig = Figure(size = (1200, 900), fontsize = 13)
    
    # Common function to add continuum boundary lines and set x-limits to axes
    function overlay_continuum!(ax)
        lines!(ax, k_dense, ω_lower; color = :white, linewidth = 2.0, label = "Lower edge")
        lines!(ax, k_dense, ω_upper; color = :white, linewidth = 2.0, linestyle = :dash, label = "Upper edge")
        xlims!(ax, 0.0, 2π)
    end
    
    # X-axis ticks for the full Brillouin zone [0, 2π]
    xtv = collect(0:π/2:2π)
    xtl = ["0", "π/2", "π", "3π/2", "2π"]

    # 1. True Auto-correlation Panel
    ax1 = Axis(fig[1, 1], title = "Route A: True Auto-correlation S_auto(k, ω)\n[Guaranteed Positive]",
               xlabel = "k", ylabel = "ω (units of J)",
               xticks = (xtv, xtl))
    hm1 = heatmap!(ax1, ks_full, omegas, S_auto_full', colormap = :inferno, interpolate = true)
    overlay_continuum!(ax1)
    Colorbar(fig[1, 2], hm1; label = "S(k, ω)")
    
    # 2. Raw Center-Site Cross-correlation Panel (showing negative peaks)
    ax2 = Axis(fig[2, 1], title = "Route B (Raw): Center-Site Cross-correlation\n[Oscillates negative for n = 3, 7, ...]",
               xlabel = "k", ylabel = "ω (units of J)",
               xticks = (xtv, xtl))
    # Diverging colormap since data has positive and negative parts
    vlim = max(maximum(abs.(S_cross_raw_full)), 1e-6)
    hm2 = heatmap!(ax2, ks_full, omegas, S_cross_raw_full', colormap = :RdBu, colorrange = (-vlim, vlim), interpolate = true)
    overlay_continuum!(ax2)
    Colorbar(fig[2, 2], hm2; label = "S(k, ω)")
    
    # 3. Corrected Center-Site Panel
    ax3 = Axis(fig[1, 3], title = "Route B (Corrected): Center-Site Cross-correlation\n[Corrected with sign(sin(k_n * j_0))]",
               xlabel = "k", ylabel = "ω (units of J)",
               xticks = (xtv, xtl))
    hm3 = heatmap!(ax3, ks_full, omegas, S_cross_corr_full', colormap = :inferno, interpolate = true)
    overlay_continuum!(ax3)
    Colorbar(fig[1, 4], hm3; label = "S(k, ω)")
    
    # 4. Spectral slice at mode n = 3 (shows detail of correction)
    # Mode n = 3 corresponds to k_3 = 3π / (N+1)
    n_slice = 3
    ax4 = Axis(fig[2, 3:4], title = "Spectral Slice at Mode n = $n_slice (k ≈ $(round(ks[n_slice]/π, digits=3))π)",
               xlabel = "ω (units of J)", ylabel = "S(k, ω)")
    lines!(ax4, omegas, S_auto[:, n_slice], label = "S_auto (Route A)", linewidth = 2.5)
    lines!(ax4, omegas, S_cross_raw[:, n_slice], label = "S_cross Raw (Negative!)", linewidth = 2.0, color = :crimson)
    lines!(ax4, omegas, S_cross_corr[:, n_slice], label = "S_cross Corrected", linewidth = 2.0, color = :forestgreen, linestyle = :dash)
    axislegend(ax4; position = :rt)
    xlims!(ax4, 0.0, omegas[end])
    
    save(filename, fig)
    println("Saved verification plot to $filename")
end

# ─────────────────────────────────────────────────────────────────────────────
# 7. MAIN DRIVER & ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

function main()
    # Parameters
    N = 11         # Chain length (odd N guarantees a single exact center site)
    J = 1.0        # Coupling
    η = 0.08       # Lorentzian broadening
    ωmax = 4.0     # Max frequency
    nω = 400       # Frequency points
    
    # Reference center site (1-based)
    j0 = div(N + 1, 2) # N=11 -> j0 = 6
    
    # Nyquist and grid time parameters
    # Nyquist limit requires dt < π / ωmax. We oversample by 4x.
    dt = π / ωmax / 4
    Tmax = 10.0 / η    # Choose Tmax to allow correlator to decay under η
    Nt = ceil(Int, Tmax / dt)
    t_grid = collect((0:(Nt - 1)) .* dt)
    
    omegas = collect(LinRange(0.0, ωmax, nω))
    ks = [π * n / (N + 1) for n in 1:N]
    
    println("="^60)
    println(" OBC Heisenberg Chain ED -> FFT Workflow Verification")
    println(" N = $N sites, J = $J, η = $η, j0 = $j0")
    println(" Time grid: Tmax = $(round(Tmax, digits=1)), dt = $(round(dt, digits=4)), Nt = $Nt")
    println("="^60)
    
    # ── Route A: Direct Auto-correlation (Theoretical Reference) ─────────────
    Ckt_auto = compute_correlator_auto(N, J, t_grid)
    S_auto = frequency_transform(Ckt_auto, t_grid, omegas, η; window_type = :none)
    run_diagnostics(S_auto, "Route A: True Auto-correlation (S_auto)")
    
    # ── Route B: Center-Site Cross-correlation (DMRG Prototype) ──────────────
    # Step 1: Real-space/time correlator (mirroring DMRG output)
    Cit = compute_correlator_center(N, J, t_grid; j0 = j0)
    
    # Step 2: Spatial standing-wave transform
    Ckt_cross = sine_transform_OBC(Cit, N)
    
    # Step 3: Temporal transform (Raw and Corrected versions)
    S_cross_raw = frequency_transform(Ckt_cross, t_grid, omegas, η; window_type = :none)
    
    # Correct for sign(sin(k_n * j_0)) to resolve the cross-correlation phase factor
    S_cross_corr = similar(S_cross_raw)
    for n in 1:N
        k_n = ks[n]
        center_amplitude = sin(k_n * j0)
        # Multiply by sign(center_amplitude) to correct the phase
        # Note: If center_amplitude is 0 (even modes), sign is 0.0, which matches physical silence.
        S_cross_corr[:, n] = S_cross_raw[:, n] * sign(center_amplitude)
    end
    
    run_diagnostics(S_cross_raw, "Route B: Raw Center-Site (S_cross_raw)")
    run_diagnostics(S_cross_corr, "Route B: Corrected Center-Site (S_cross_corr)")
    
    # Plotting & Verification
    filename = "sqw_obc_verification.png"
    plot_results(ks, omegas, S_auto, S_cross_raw, S_cross_corr, N, J, η, filename)
    
    println("="^60)
    println(" Verification complete.")
    println("="^60)
end

# Execute main
main()
