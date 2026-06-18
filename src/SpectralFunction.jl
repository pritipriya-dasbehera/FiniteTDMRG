module SpectralFunction

using FFTW

export spatial_ft
export apply_window
export temporal_ft
export compute_sqw

# -----------------------------------------------------------------------
# Overview
#
# Converts the real-space, real-time correlator matrix
#
#   C(j, t)  [N × T  ComplexF64]
#
# into the dynamical structure factor
#
#   S(q, omega)  [N × Nomega  Float64]
#
# via three sequential steps:
#
#   1. Spatial FT:   C(j,t) → C(q,t)   FFT over the j index, centered on i0
#   2. Windowing:    C(q,t) → C(q,t) * w(t)   Gaussian envelope
#   3. Temporal FT:  C(q,t) → S(q,omega)   FFT over the t index
#
# Each step is a pure function: no ITensors, no MPS, no side effects.
# The module can be used with any C(j,t) source (tDMRG or ED).
#
# Conventions
# -----------
# Spatial FT (relative to the reference/source site i0):
#   C(q,t) = Σⱼ e^{-iq(j-i0)} C(j,t)
#   q_n = 2π n / N,   n = 0, 1, …, N-1
#
#   IMPORTANT: the phase is referenced to i0, the site where the
#   excitation Sᶻ was applied at t=0 — NOT to the lab-frame site 1.
#
#   IMPLEMENTATION NOTE: this is computed via a DIRECT DFT matrix
#   (phi[k,j] = e^{-iq_k(j-i0)}), NOT via Julia's `fft`. Julia's `fft`
#   uses the e^{-iqj'} convention internally with j' = j-1 (0-indexed,
#   referenced to site 1), and combining that with an i0-offset phase
#   correction is error-prone — an earlier version of this code mixed
#   the two and produced a residual phase e^{-2iq(i0-1)} that broke
#   S(q,omega) = S(-q,omega). For the system sizes here (N ≲ 20), the direct
#   O(N²T) DFT matrix is microseconds and removes all ambiguity.
#
#   A chain mirror-symmetric about i0 (C(j,t) = C(2i0-j,t), i.e.
#   C(d,t) = C(-d,t) for d=j-i0) satisfies C(q,t) = C(-q,t) exactly
#   under this convention, giving S(q,omega) = S(-q,omega) as expected for an
#   odd-N open chain with the excitation at the center site.
#
# Temporal FT:
#   S(q,omega) = Re[ ∫ dt e^{iomegat} C(q,t) ]
#   Discretized as  S(q,omega) = Re[ Σₖ e^{iomegaₖ tₖ} C(q,tₖ) Δt ]
#   omega_m = 2π m / (N_t Δt),   m = 0, 1, …, N_t-1  (fftfreq-ordered)
#
#   Implemented as real(fft(conj(C_qt_w), 2)) * dt — see derivation
#   in the temporal_ft docstring. This part was already correct.
#
# Gaussian window:
#   w(t) = exp(-t² / 2σ²)
#   Default σ = t_max / 4  (standard in the tDMRG spectral literature)
# -----------------------------------------------------------------------

# -----------------------------------------------------------------------
# Step 1 — Spatial Fourier transform (centered on the source site i0)
# -----------------------------------------------------------------------

# """
#     spatial_ft(C_jt, i0) -> (q_vals, C_qt)
#
# Fourier transform C(j,t) → C(q,t) over the spatial index j, with the
# phase referenced to the source site `i0` (1-indexed):
#
#     C(q,t) = Σⱼ e^{-iq(j-i0)} C(j,t)
#
# # Arguments
# - `C_jt :: Matrix{ComplexF64}` — N × T correlator matrix (rows = sites, cols = times)
# - `i0   :: Int`                — 1-indexed source/reference site
#
# # Returns
# - `q_vals :: Vector{Float64}` — N momenta in [0, 2π), fftfreq-ordered
# - `C_qt   :: Matrix{ComplexF64}` — N × T matrix in (q, t) space
#
# # Notes
# Use `fftshift` on both `q_vals` and `C_qt` (along dim 1) if you want
# momenta ordered from -π to π.
#
# Implemented as a direct DFT matrix phi[k,j] = e^{-iq_k(j-i0)}, C_qt = phi * C_jt.
# This is O(N²T) — negligible for N ≲ 20 — and avoids any ambiguity from
# combining `fft`'s internal sign convention with an i0 offset (see module
# docstring for why that combination is error-prone).
#
# The `i0` reference matters physically: without it, C(q,t) carries a
# residual phase that distorts S(q,omega) after `temporal_ft` takes a real part,
# and breaks the S(q,omega) = S(-q,omega) symmetry expected for a centrosymmetric chain.
# """
"""
Spatial Discrete Fourier Transform (manual, no FFTW)

Transforms C_jt[j, t] from real-space index j to wavevector q.

The DFT is defined as:
    C(q, t) = Σ_j  C(j, t) * exp(-i * q * (j - i0))

where q = 2π k / N  for k = -N/2, ..., N/2 - 1  (centered grid)

Arguments:
  C_jt : N × T matrix (rows = sites j=1..N, cols = time steps)
  i0   : reference site for the phase origin (e.g. the source site)

Returns:
  q_vals : length-N vector of wavevectors in (-π, π]
  C_qt   : N × T matrix in q-space
"""
function spatial_ft(C_jt::Matrix{ComplexF64}, i0::Int)
    N, T = size(C_jt)

    # 1. Standing wave modes k_n for n = 1..N
    ks = [π * n / (N + 1) for n in 1:N]

    # 2. Symmetric grid spanning [0, 2π] of size 2N + 3 (uniform spacing Δk = π/(N+1))
    q_vals = vcat(0.0, ks, π, 2π .- reverse(ks), 2π)

    # 3. Sine transform + sign correction
    C_qt_sym = zeros(ComplexF64, 2N + 3, T)
    pre = sqrt(2.0 / (N + 1))

    for n in 1:N
        k_n = ks[n]
        factor = pre * sign(sin(k_n * i0))

        for t in 1:T
            acc = zero(ComplexF64)
            for j in 1:N
                acc += C_jt[j, t] * sin(k_n * j)
            end
            val = factor * acc

            # Map symmetrically to the [0, 2π] grid:
            # Index 1: 0.0 (value 0)
            # Index 2 to N+1: ks (value val)
            # Index N+2: π (value 0)
            # Index N+3 to 2N+2: 2π - reverse(ks) (value val from reverse mapping)
            # Index 2N+3: 2π (value 0)
            C_qt_sym[1 + n, t] = val
            C_qt_sym[2N + 3 - n, t] = val
        end
    end

    return q_vals, C_qt_sym
end

# -----------------------------------------------------------------------
# Step 2 — Gaussian window
# -----------------------------------------------------------------------

"""
    apply_window(C_qt, times; sigma=nothing) -> Matrix{ComplexF64}

Multiply C(q,t) by a Gaussian window w(t) = exp(-t²/2σ²) along the
time axis to suppress Gibbs ringing from the finite time cutoff.

# Arguments
- `C_qt  :: Matrix{ComplexF64}` — N × T matrix in (q, t) space
- `times :: Vector{Float64}`    — T time points (must start at 0)

# Keyword arguments
- `sigma :: Real` — Gaussian width. Default: t_max / 4.

# Notes
Larger σ → sharper frequency resolution but more ringing.
Smaller σ → smoother spectrum but broader peaks.
σ = t_max/4 is a standard choice in the tDMRG literature.
"""
function apply_window(
    C_qt::Matrix{ComplexF64},
    times::Vector{Float64};
    sigma::Union{Real, Nothing}=nothing
)
    tmax  = times[end]
    σ     = isnothing(sigma) ? tmax / 4 : Float64(sigma)

    # Gaussian envelope: shape (1, T) for broadcasting across q rows
    w = exp.(-(times .^ 2) ./ (2σ^2))'   # 1 × T

    return C_qt .* w
end

# -----------------------------------------------------------------------
# Step 3 — Temporal Fourier transform
# -----------------------------------------------------------------------

"""
    temporal_ft(C_qt_w, times) -> (omega_vals, S_qw)

Fourier transform windowed C(q,t) → S(q,omega) over the time axis.

    S(q,omega) = Re[ Σₖ e^{iomegaₖ tₖ} C(q,tₖ) Δt ]

Taking the real part is physical: S(q,omega) is the spectral weight and
must be real. The imaginary residual is purely numerical noise from
the finite time window — PROVIDED C(q,t) was computed with the correct
spatial phase reference (see `spatial_ft`).

# Arguments
- `C_qt_w :: Matrix{ComplexF64}` — N × T windowed correlator
- `times  :: Vector{Float64}`    — T uniformly-spaced time points

# Returns
- `omega_vals :: Vector{Float64}` — Nomega frequency values (fftfreq-ordered)
- `S_qw       :: Matrix{Float64}` — N × Nomega spectral weight matrix

# Notes
Use `fftshift` on both outputs (along dim 2 for S_qw) to get omega ordered
from -omega_max to +omega_max.
"""
function temporal_ft(
    C_qt::Matrix{ComplexF64},
    times::Vector{Float64}
)
    N, T = size(C_qt)
    dt = times[2] - times[1]

    # omega grid: same spacing as fftfreq(T, 1/dt) * 2π, but centered and sorted
    omega_vals = 2π .* collect(-0.5:1/T:0.5) ./ dt

    S_qw = zeros(Float64, N, T+1)

    for m in 1:T+1                          # loop over frequencies
        omega = omega_vals[m]
        for k in 1:N                      # loop over wavevectors
            acc = zero(ComplexF64)
            for t_idx in 1:T             # loop over time steps
                t = times[t_idx]
                # e^{+iomegat} convention (matches your fft+conj approach)
                acc += C_qt[k, t_idx] * exp(im * omega * t)
            end
            S_qw[k, m] = real(acc) * dt
        end
    end

    return omega_vals, S_qw
end

"""
    temporal_ft(C_qt, times, omega_vals, η; window_type, gaussian_sigma) -> Matrix{Float64}

Perform the physical temporal Fourier transform matching `heis_sqw_obc.jl`:
    S(q, ω) = 1/π Re ∫_0^Tmax e^{(iω - η)t} W(t) C(q, t) dt
using trapezoidal integration.
"""
function temporal_ft(
    C_qt::Matrix{ComplexF64},
    times::Vector{Float64},
    omega_vals::Vector{Float64},
    η::Float64;
    window_type::Symbol = :none,
    gaussian_sigma::Union{Real, Nothing} = nothing
)
    N, T = size(C_qt)
    dt = times[2] - times[1]
    Tmax = times[end]
    σ = isnothing(gaussian_sigma) ? Tmax / 4 : Float64(gaussian_sigma)

    nomega = length(omega_vals)
    S_qw = zeros(Float64, N, nomega)

    # Initialize integration weights (trapezoidal rule)
    weights = ones(Float64, T)
    if T > 1
        weights[1] = 0.5
        weights[end] = 0.5
    end

    # Apply selected window function
    for it in 1:T
        t = times[it]
        if window_type == :hann
            weights[it] *= cos(π * t / (2.0 * Tmax))^2
        elseif window_type == :gaussian
            weights[it] *= exp(-t^2 / (2.0 * σ^2))
        elseif window_type == :none
            # No additional windowing
        else
            error("Unknown window_type: $window_type. Choose :none, :hann, or :gaussian.")
        end
    end

    # Integrate over time for each frequency ω and mode index k
    for (iω, ω) in enumerate(omega_vals)
        # Decay and Fourier oscillation kernel: W(t) * e^{(iω - η)t}
        kernel = weights .* cis.(ω .* times) .* exp.(-η .* times)

        for k in 1:N
            val = sum(kernel .* C_qt[k, :])
            S_qw[k, iω] = (dt / π) * real(val)
        end
    end

    return S_qw
end

# -----------------------------------------------------------------------
# Convenience wrapper
# -----------------------------------------------------------------------

"""
    compute_sqw(C_jt, times, i0; η=0.08, omega_vals=nothing, window_type=:none, sigma=nothing, shift=true)
    -> (q_vals, omega_vals, S_qw)

Full pipeline: C(j,t) → S(q,omega) in one call.
Uses the standing-wave sine transform and the physical Fourier transform
with Lorentzian broadening (η) and trapezoidal integration.
"""
function compute_sqw(
    C_jt::Matrix{ComplexF64},
    times::Vector{Float64},
    i0::Int;
    η::Float64 = 0.08,
    omega_vals::Union{Vector{Float64}, Nothing} = nothing,
    window_type::Symbol = :none,
    sigma::Union{Real, Nothing} = nothing,
    shift::Bool = true
)
    q_vals, C_qt = spatial_ft(C_jt, i0)

    T = length(times)
    dt = times[2] - times[1]
    omegas = isnothing(omega_vals) ? 2π .* collect(-0.5:1/T:0.5) ./ dt : omega_vals

    # If sigma is provided, default window_type to :gaussian for backward compatibility
    w_type = !isnothing(sigma) && window_type == :none ? :gaussian : window_type

    S_qw = temporal_ft(C_qt, times, omegas, η; window_type=w_type, gaussian_sigma=sigma)

    return q_vals, omegas, S_qw
end

end # module SpectralFunction
