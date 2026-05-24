"""
Mpemba Effect Thermodynamic Simulation Engine
==============================================
Models the cooling curves of two bodies of water with different initial
temperatures using:
  1. 1D Heat Diffusion  (implicit Crank-Nicolson PDE solver)
  2. Evaporative Mass Loss  (Hertz-Knudsen proxy)
  3. Non-Linear Convection  (dynamic Newton cooling at boundaries)

Outputs a Matplotlib graph and prints the exact freezing timestamps.
"""

import numpy as np
from scipy.linalg import solve_banded
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import matplotlib

# ============================================================================
# SIMULATION PARAMETERS — edit these for test runs
# ============================================================================

# Environment
T_AMBIENT       = -20.0       # Freezer ambient temperature (°C)
T_FREEZE        = 0.0         # Target freezing temperature (°C)

# Water bodies — initial temperatures
T_INIT_COLD     = 35.0        # Initial temperature of "cold" sample (°C)
T_INIT_HOT      = 80.0        # Initial temperature of "hot" sample (°C)

# Physical properties of water (approximate)
DENSITY         = 997.0       # kg/m³
SPECIFIC_HEAT   = 4186.0      # J/(kg·K)
THERMAL_DIFF    = 1.43e-7     # Thermal diffusivity α (m²/s) for water
THERMAL_COND    = 0.6         # Thermal conductivity k (W/(m·K))

# Geometry — modelled as a cylindrical container of water (1-D along depth)
SLAB_THICKNESS  = 0.04        # Depth of water (m)  ~4 cm
SURFACE_AREA    = 0.005       # Exposed surface area (m²)  ~7 cm × 7 cm

# Initial mass (derived, but over-ridable)
INIT_MASS       = DENSITY * SLAB_THICKNESS * SURFACE_AREA   # ~199 g

# Evaporation (Hertz-Knudsen proxy)
EVAP_RATE_CONST = 6.2e-5      # Evaporation rate constant (kg/(m²·s·K²))
                               # Tuned so that hotter water loses
                               # meaningfully more mass than colder water.
LATENT_HEAT_VAP = 2.26e6      # Latent heat of vaporisation (J/kg)

# Convection (Newton cooling at boundary)
H_BASE          = 20.0        # Base heat-transfer coefficient (W/(m²·K))
H_SCALE_FACTOR  = 1.4         # Non-linear scaling exponent for ΔT
                               # h_eff = H_BASE * (1 + |ΔT/ΔT_ref|^H_SCALE_FACTOR)
DELTA_T_REF     = 20.0        # Reference ΔT for scaling (°C)

# Boundary Layer Proxy
SURFACE_RESISTIVITY = 0.001   # Boundary layer proxy (R_s) that throttles convection based on internal temperature gradient

# Numerical solver
NX              = 51          # Number of spatial grid points
DT              = 0.5         # Time step (s)  — Crank-Nicolson is unconditionally stable
T_MAX           = 7200.0      # Maximum simulation time (s)  — 2 hours

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def effective_h(T_surface: float, T_subsurface: float, dx: float) -> float:
    """
    Dynamic heat-transfer coefficient that scales non-linearly with the
    temperature differential between the water surface and ambient air,
    and is dynamically throttled by the boundary surface resistivity (R_s)
    as a function of the internal temperature gradient.
    """
    delta_T = abs(T_surface - T_AMBIENT)
    h_base_dynamic = H_BASE * (1.0 + (delta_T / DELTA_T_REF) ** H_SCALE_FACTOR)
    
    # Throttle by surface resistivity and temperature gradient
    gradient = abs(T_surface - T_subsurface) / dx
    h_eff = h_base_dynamic / (1.0 + SURFACE_RESISTIVITY * gradient)
    return h_eff


def evaporation_mass_loss_rate(T_surface: float) -> float:
    """
    Hertz-Knudsen proxy: mass flux (kg/(m²·s)) due to evaporation.
    Only evaporates when surface is above 0 °C.
    Scales as T² to approximate the Clausius-Clapeyron relationship
    where saturation vapour pressure grows super-linearly with temperature.
    """
    if T_surface <= T_FREEZE:
        return 0.0
    dT = T_surface - T_FREEZE
    return EVAP_RATE_CONST * dT ** 2


# ============================================================================
# SIMULATION CORE
# ============================================================================

def run_simulation(T_init: float, label: str):
    """
    Run a full 1-D heat-diffusion simulation for a single body of water
    using a Crank-Nicolson (implicit) scheme for unconditional stability.

    The simulation couples:
      - 1D heat diffusion through the slab (Crank-Nicolson)
      - Convective boundary condition at the exposed surface (top)
      - Insulated boundary at the bottom (container base)
      - Evaporative mass & energy loss from the surface

    Returns
    -------
    times      : ndarray   Time values (s)
    T_avg      : ndarray   Volume-averaged temperature at each time step (°C)
    t_freeze   : float     Time (s) when average temp first hits 0 °C
    mass_hist  : ndarray   Mass remaining at each recorded time step (kg)
    """
    dx = SLAB_THICKNESS / (NX - 1)

    # Initial temperature profile — uniform
    T = np.full(NX, T_init, dtype=np.float64)

    # State
    mass      = INIT_MASS
    n_steps   = int(T_MAX / DT)
    rec_every = max(1, int(1.0 / DT))  # record every ~1 s

    times      = []
    T_avg_hist = []
    mass_hist  = []
    t_freeze   = np.inf

    for step in range(n_steps + 1):
        t = step * DT

        # ---- record ----
        if step % rec_every == 0:
            T_avg_now = np.mean(T)
            times.append(t)
            T_avg_hist.append(T_avg_now)
            mass_hist.append(mass)

            if T_avg_now <= T_FREEZE and t_freeze == np.inf:
                t_freeze = t

        # Stop early if frozen
        if t_freeze != np.inf and t > t_freeze + 10:
            break

        # ---- current geometry ----
        thickness = mass / (DENSITY * SURFACE_AREA)
        if thickness < 1e-5:
            thickness = 1e-5
        dx = thickness / (NX - 1)

        # ---- evaporation ----
        T_surface = T[-1]
        dm_rate = evaporation_mass_loss_rate(T_surface)  # kg/(m²·s)
        dm = dm_rate * SURFACE_AREA * DT                 # kg lost this step

        # Cap mass loss to prevent instability (max 1% per step)
        if dm > mass * 0.01:
            dm = mass * 0.01

        mass -= dm
        if mass <= 1e-6:
            mass = 1e-6

        # Evaporative cooling: latent heat drawn from entire water body
        if mass > 0 and dm > 0:
            dT_evap = (dm * LATENT_HEAT_VAP) / (mass * SPECIFIC_HEAT)
            T -= dT_evap  # uniform bulk cooling

        # ---- 1-D heat diffusion (Crank-Nicolson implicit) ----
        alpha = THERMAL_DIFF
        r = alpha * DT / (2.0 * dx**2)  # CN parameter (half of explicit CFL)

        # Build tridiagonal system: A · T^{n+1} = B · T^n
        # Interior: (1+2r)T_i^{n+1} - r(T_{i-1}^{n+1} + T_{i+1}^{n+1})
        #         = (1-2r)T_i^n     + r(T_{i-1}^n     + T_{i+1}^n)

        # Right-hand side
        rhs = np.zeros(NX)
        for i in range(1, NX - 1):
            rhs[i] = (1 - 2*r) * T[i] + r * (T[i-1] + T[i+1])

        # Bottom BC: insulated (dT/dx = 0) → T[0] = T[1]
        rhs[0] = T[0]  # will be overwritten by BC

        # Top BC: convective Robin condition
        h = effective_h(T[-1], T[-2], dx)
        Bi = h * dx / THERMAL_COND  # Biot number at surface

        # Robin BC: -k dT/dx = h(T_s - T_amb)
        # CN discretisation at surface:
        rhs[-1] = (1 - 2*r) * T[-1] + 2*r * T[-2] + 2*r*Bi * T_AMBIENT

        # Build banded matrix for solve_banded
        # Bands: ab[0] = upper diagonal, ab[1] = main diagonal, ab[2] = lower diagonal
        ab = np.zeros((3, NX))

        # Interior rows
        for i in range(1, NX - 1):
            ab[0, i+1] = -r          # upper diagonal (i, i+1): actually stored at ab[0, i+1]
            ab[1, i]   = 1 + 2*r     # main diagonal
            ab[2, i-1] = -r          # lower diagonal (i, i-1): actually stored at ab[2, i-1]

        # Bottom BC: T[0] = T[1]  →  T[0] - T[1] = 0
        ab[1, 0] = 1.0
        ab[0, 1] = -1.0
        rhs[0] = 0.0

        # Top BC: Robin
        ab[1, -1] = 1 + 2*r + 2*r*Bi
        ab[2, -2] = -2*r
        # rhs[-1] already set above

        # Solve tridiagonal system
        T_new = solve_banded((1, 1), ab, rhs)

        # Clamp to physical range
        T_new = np.clip(T_new, T_AMBIENT, 100.0)

        T = T_new

    times      = np.array(times)
    T_avg_hist = np.array(T_avg_hist)
    mass_hist  = np.array(mass_hist)

    return times, T_avg_hist, t_freeze, mass_hist


# ============================================================================
# MAIN — run both simulations & plot
# ============================================================================

def main():
    print("=" * 62)
    print("  Mpemba Effect — Thermodynamic Simulation Engine")
    print("=" * 62)
    print(f"  Ambient temperature : {T_AMBIENT} °C")
    print(f"  Initial mass        : {INIT_MASS*1000:.1f} g")
    print(f"  Slab thickness      : {SLAB_THICKNESS*100:.1f} cm")
    print(f"  Surface area        : {SURFACE_AREA*1e4:.1f} cm²")
    print(f"  Spatial nodes       : {NX}")
    print(f"  Time step           : {DT} s")
    print(f"  Max sim time        : {T_MAX} s")
    print("-" * 62)

    # Run simulations
    t1, T1, tf1, m1 = run_simulation(T_INIT_COLD, "Cold")
    t2, T2, tf2, m2 = run_simulation(T_INIT_HOT,  "Hot")

    # Print freezing times
    def fmt_time(t):
        if t == np.inf:
            return "did not freeze"
        return f"t = {t:.2f} s  ({t/60:.2f} min)"

    print(f"\n  Sample @ {T_INIT_COLD}°C  →  reaches 0°C at  {fmt_time(tf1)}")
    print(f"  Sample @ {T_INIT_HOT}°C  →  reaches 0°C at  {fmt_time(tf2)}")

    # Mass report
    if len(m1) > 0 and len(m2) > 0:
        print(f"\n  Final mass  {T_INIT_COLD}°C sample : {m1[-1]*1000:.1f} g  "
              f"(lost {(1 - m1[-1]/INIT_MASS)*100:.1f}%)")
        print(f"  Final mass  {T_INIT_HOT}°C sample : {m2[-1]*1000:.1f} g  "
              f"(lost {(1 - m2[-1]/INIT_MASS)*100:.1f}%)")

    if tf2 < tf1:
        print(f"\n  ✓ Mpemba effect observed!  Hot water froze "
              f"{(tf1 - tf2):.1f} s ({(tf1 - tf2)/60:.1f} min) earlier.")
    elif tf1 < tf2:
        print(f"\n  ✗ No Mpemba effect: cold water froze "
              f"{(tf2 - tf1):.1f} s ({(tf2 - tf1)/60:.1f} min) earlier.")
    else:
        print(f"\n  ≈ Both samples froze at approximately the same time.")

    print("=" * 62)

    # ---- Matplotlib plot ----
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 9), dpi=120,
                                   gridspec_kw={"height_ratios": [3, 1]},
                                   sharex=True)
    fig.patch.set_facecolor("#0d1117")

    # ------ Top panel: Temperature ------
    ax.set_facecolor("#161b22")

    ax.plot(t1 / 60, T1, color="#f97583", linewidth=2.4,
            label=f"Initial {T_INIT_COLD}°C", zorder=3)
    ax.plot(t2 / 60, T2, color="#58a6ff", linewidth=2.4,
            label=f"Initial {T_INIT_HOT}°C", zorder=3)

    # Freezing markers
    if tf1 != np.inf:
        ax.axvline(tf1 / 60, color="#f97583", linestyle="--", alpha=0.4, linewidth=1)
        ax.plot(tf1 / 60, 0, "D", color="#f97583", markersize=10, zorder=5,
                markeredgecolor="white", markeredgewidth=1.2)
    if tf2 != np.inf:
        ax.axvline(tf2 / 60, color="#58a6ff", linestyle="--", alpha=0.4, linewidth=1)
        ax.plot(tf2 / 60, 0, "D", color="#58a6ff", markersize=10, zorder=5,
                markeredgecolor="white", markeredgewidth=1.2)

    ax.axhline(T_FREEZE, color="#8b949e", linestyle=":", alpha=0.5,
               linewidth=1, label="0°C (freezing)")

    ax.set_ylabel("Average Temperature (°C)", fontsize=13, color="#c9d1d9", labelpad=10)
    ax.set_title("Thermodynamic Cooling Curves and Phase Change Transition",
                 fontsize=16, color="#f0f6fc", fontweight="bold", pad=15)

    ax.tick_params(colors="#8b949e", labelsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color("#30363d")

    ax.legend(fontsize=11, loc="upper right",
              facecolor="#21262d", edgecolor="#30363d", labelcolor="#c9d1d9")
    ax.grid(True, alpha=0.12, color="#8b949e")

    # Annotation box
    annotation_lines = []
    if tf1 != np.inf:
        annotation_lines.append(f"{T_INIT_COLD}°C → 0°C at {tf1/60:.1f} min")
    if tf2 != np.inf:
        annotation_lines.append(f"{T_INIT_HOT}°C → 0°C at {tf2/60:.1f} min")
    if tf2 < tf1:
        annotation_lines.append(f"Δt = {(tf1-tf2)/60:.1f} min  (Mpemba ✓)")
    if annotation_lines:
        box_text = "\n".join(annotation_lines)
        ax.text(0.03, 0.55, box_text, transform=ax.transAxes,
                fontsize=10, color="#c9d1d9", verticalalignment="top",
                fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#21262d",
                          edgecolor="#30363d", alpha=0.9))

    # ------ Bottom panel: Mass ------
    ax2.set_facecolor("#161b22")
    ax2.plot(t1 / 60, m1 * 1000, color="#f97583", linewidth=1.8,
             label=f"{T_INIT_COLD}°C mass", alpha=0.8)
    ax2.plot(t2 / 60, m2 * 1000, color="#58a6ff", linewidth=1.8,
             label=f"{T_INIT_HOT}°C mass", alpha=0.8)

    ax2.set_xlabel("Time (minutes)", fontsize=13, color="#c9d1d9", labelpad=10)
    ax2.set_ylabel("Mass (g)", fontsize=13, color="#c9d1d9", labelpad=10)
    ax2.tick_params(colors="#8b949e", labelsize=11)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for spine in ax2.spines.values():
        spine.set_color("#30363d")
    ax2.legend(fontsize=10, loc="upper right",
               facecolor="#21262d", edgecolor="#30363d", labelcolor="#c9d1d9")
    ax2.grid(True, alpha=0.12, color="#8b949e")

    plt.tight_layout()
    plt.savefig("mpemba_cooling_curves.png", dpi=150, facecolor=fig.get_facecolor())
    plt.show()
    print("\n  Plot saved to  mpemba_cooling_curves.png")


if __name__ == "__main__":
    main()
