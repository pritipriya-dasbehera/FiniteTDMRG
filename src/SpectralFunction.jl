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
#     q_vals = 2π .* collect(-0.5:1/N:0.5)[1:end-1]
    q_vals = 2π .* collect(-0.5:1/N:0.5)
    C_qt = zeros(ComplexF64, N+1, T)
    for k in 1:N+1                          # loop over wavevectors
        q = q_vals[k]
        for t in 1:T                      # loop over time steps
            acc = zero(ComplexF64)
            for j in 1:N                  # loop over real-space sites
                acc += C_jt[j, t] * exp(-im * q * (j - i0))
            end
            C_qt[k, t] = acc
        end
    end

    return q_vals, C_qt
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
#     omega_vals = 2π .* collect(-0.5:1/T:0.5)[1:end-1] ./ dt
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
#             S_qw[k, m] = real(acc) * dt
            S_qw[k, m] = real(acc) * dt
        end
    end
#     println(omega_vals)

    return omega_vals, S_qw
end

# -----------------------------------------------------------------------
# Convenience wrapper
# -----------------------------------------------------------------------

"""
    compute_sqw(C_jt, times, i0; sigma=nothing, shift=true)
    -> (q_vals, omega_vals, S_qw)

Full pipeline: C(j,t) → S(q,omega) in one call.

Steps:
  1. `spatial_ft`   : C(j,t) → C(q,t), phase referenced to source site i0
  2. `apply_window` : C(q,t) → C(q,t) * w(t)   [Gaussian]
  3. `temporal_ft`  : C(q,t) → S(q,omega)

# Arguments
- `C_jt  :: Matrix{ComplexF64}` — N × T correlator (rows=sites, cols=times)
- `times :: Vector{Float64}`    — T uniformly-spaced time points
- `i0    :: Int`                — 1-indexed source/reference site
                                   (the site where Sᶻ was applied at t=0)

# Keyword arguments
- `sigma  :: Real`  — Gaussian window width (default: t_max/4)
- `shift  :: Bool`  — if true (default), apply fftshift so that q ∈ (-π, π]
                      and omega is ordered from -omega_max to +omega_max

# Returns
- `q_vals    :: Vector{Float64}` — N momenta
- `omega_vals:: Vector{Float64}` — Nomega frequencies
- `S_qw      :: Matrix{Float64}` — N × Nomega spectral weight

# Example
```julia
i0 = (N+1) ÷ 2
q, omega, Sqw = compute_sqw(C_jt, times, i0; sigma=tmax/4)
heatmap(q, omega, Sqw')
```
"""
function compute_sqw(
    C_jt::Matrix{ComplexF64},
    times::Vector{Float64},
    i0::Int;
    sigma::Union{Real, Nothing}=nothing,
    shift::Bool=true
)
    q_vals,    C_qt   = spatial_ft(C_jt, i0)
#     C_qt_w            = apply_window(C_qt, times; sigma=sigma)
    C_qt_w            = C_qt
    omega_vals, S_qw  = temporal_ft(C_qt_w, times)

#     if shift
        # fftshift reorders both axes: q from [0,2π) → (-π,π]
        #                              omega from [0,omega_max,-omega_max,0) → [-omega_max,omega_max]
#         q_vals     = fftshift(q_vals)
#         omega_vals = fftshift(omega_vals)
#         S_qw       = fftshift(S_qw, (1, 2))
#     end

    return q_vals, omega_vals, S_qw
end

end # module SpectralFunction
