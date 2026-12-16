# Scanning Laser Microscope (SLM) Superconducting Bridge Simulator — Master Project Specification

> **Document Purpose:** This is an exhaustive engineering and mathematical specification for implementing the `slm_sim` Python package. A separate coding agent will implement the entire codebase directly from this document. Every module boundary, coordinate convention, equation, type signature, edge case, coding rule, and verification tolerance defined here is **binding**.

---

## 1. Project Goal, Physical Context & Scope

### 1.1 Scientific & Engineering Goal
Implement a well-structured, thoroughly tested Python package (`slm_sim`) that simulates the DC (and quasi-static kHz lock-in) electrical response of a patterned 2D superconducting thin-film sample—specifically a **4-wire terminal microbridge** with transversal voltage lines—when scanned by a focused laser in a Scanning Laser Microscope (SLM / LTSLM).

Given:
- A 2D thin-film sample geometry (default: 4-wire microbridge with current leads $I^+, I^-$ and transversal voltage lines $V^+, V^-$),
- Sample bath temperature $T_0$ and material parameters ($T_c, J_{c0}, \rho_N$, thickness $d$),
- A bias current $I_{\text{bias}}$ (default: constant-current bias mode; voltage bias optional),
- A laser spot center $(x_L, y_L)$ inducing a prescribed temperature elevation $\Delta T(x, y; x_L, y_L)$ (default: Lorentzian),

the module must:
1. Compute the 2D temperature distribution $T(x, y) = T_0 + \Delta T(x, y; x_L, y_L)$ across the sample.
2. Solve the nonlinear 2D current continuity problem to obtain the spatial **supercurrent density** $\mathbf{J}_s(x, y)$, **normal current density** $\mathbf{J}_n(x, y)$, **total current density** $\mathbf{J}(x, y) = \mathbf{J}_s + \mathbf{J}_n$, **electric field** $\mathbf{E}(x, y) = -\nabla \phi(x, y)$, and **electrostatic potential** $\phi(x, y)$.
3. Measure the **voltage** $V = \phi(V^+) - \phi(V^-)$ between the two transversal voltage probe lines (or between any two arbitrary coordinates on the sample), as well as the photoresponse $\Delta V = V(x_L, y_L) - V_{\text{dark}}$, 2D SLM raster maps $V(x_L, y_L)$, $I\text{–}V$ curves, and quasi-static kHz lock-in harmonics.

### 1.2 Physical Regime & Scale
- **Lateral dimensions:** Bridge length/width and laser spot size are comparable: $1\text{–}10\,\mu\text{m}$ (e.g., bridge $12 \times 4\,\mu\text{m}$, voltage arms $1\,\mu\text{m}$ wide, laser HWHM $r_0 \approx 1\text{–}2\,\mu\text{m}$).
- **Thin-film limit:** Film thickness $d \sim 20\text{–}100\text{ nm} \ll W, L$, allowing a 2D planar transport description with sheet current $\mathbf{K}(x,y) = d\,\mathbf{J}(x,y)$.
- **Continuum limit:** Bridge width $W \gg \xi$ (superconducting coherence length, typically $5\text{–}40\text{ nm}$), justifying a local continuum constitutive law $\mathbf{J}(\mathbf{E}, T)$ rather than microscopic Time-Dependent Ginzburg–Landau (TDGL).
- **Thermal decoupling (v1):** The laser exclusively induces an explicit temperature profile $\Delta T(x, y; x_L, y_L)$ with no thermal back-reaction from Joule heating ($\mathbf{J}\cdot\mathbf{E}$).

### 1.3 Explicit v1 Non-Goals (Phase 2 Roadmap)
Do **not** implement the following in v1, though interfaces must remain clean so they can be added later:
- 2D steady-state/transient heat diffusion solver or self-consistent Joule heating ($\mathbf{J}\cdot\mathbf{E}$ thermal runaway).
- High-frequency AC/RF complex two-fluid impedance ($\omega > 0$, kinetic inductance $L_k$).
- Magnetic self-field / Pearl-length ($\Lambda = 2\lambda^2/d$) Meissner current-crowding effects.
- Discrete vortex dynamics / TDGL / phase-slip line kinetics.

---

## 2. Physics Model & Exact Governing Equations

### 2.1 Applicability of the Two-Fluid Model at DC (Advisory Summary)
1. **Why the textbook *linear* AC two-fluid model fails at DC:**
   In the classical Gorter–Casimir / London two-fluid model, the complex conductivity is
   $$\sigma(\omega, T) = \sigma_n(T) - \frac{i}{\omega \mu_0 \lambda^2(T)}.$$
   At DC ($\omega \to 0$), the superfluid conductivity diverges ($\sigma_s \to \infty$). Consequently, any superconducting bypass around a localized hot spot shorts out the normal channel ($\mathbf{E} = \mathbf{0}$, $\mathbf{J}_n = \mathbf{0}$), predicting $V = 0$ unless the laser heats the *entire* bridge cross-section above $T_c$. It misses the central mechanism of DC SLM: **current diversion around the hot spot causing current crowding that pushes surrounding regions past $J_c(T)$**.
2. **Selected v1 Model — Nonlinear DC Two-Fluid (Parallel Normal + Saturating Supercurrent):**
   In the continuum thin-film regime ($W \gg \xi$) under DC current bias, total current splits locally into parallel normal and superconducting channels:
   $$\mathbf{J}(\mathbf{E}, T) = \mathbf{J}_n(\mathbf{E}, T) + \mathbf{J}_s(\mathbf{E}, T) = \sigma_n(T)\,\mathbf{E} + J_c(T)\,f\!\left(\frac{|\mathbf{E}|}{E_0}\right)\frac{\mathbf{E}}{|\mathbf{E}|}.$$
   - Where $T < T_c$ and $|\mathbf{J}| < J_c(T)$: $|\mathbf{E}| \ll E_0$, so $\mathbf{J}_n \approx \mathbf{0}$ and supercurrent $\mathbf{J}_s$ carries the current and bends smoothly around hot or defective regions.
   - Where $T < T_c$ and local current crowding or suppressed $J_c(T)$ causes $|\mathbf{J}| > J_c(T)$: $|\mathbf{J}_s|$ saturates at $J_c(T)$ and the excess current enters the normal channel $\mathbf{J}_n = \sigma_n(T)\mathbf{E}$, generating a nonzero local electric field $\mathbf{E}$ and measurable voltage $V$.
   - Where $T \ge T_c$: $J_c(T) = 0$, so $\mathbf{J}_s = \mathbf{0}$ and $\mathbf{J} = \mathbf{J}_n = \sigma_n(T)\mathbf{E}$ (pure Ohm's law).

### 2.2 Decision on Normal Conductivity $\sigma_n(T)$ Below $T_c$
- **Default Choice:** Constant normal-state conductivity $\sigma_n(T) = \sigma_N = 1/\rho_N$ independent of $T$ below $T_c$.
- **Physical Justification:** In DC overcritical / resistive microbridge states ($|\mathbf{J}| > J_c(T)$), excess current behaves resistively with differential resistance asymptotically equal to the normal-state resistance $R_N = \rho_N L / (Wd)$ (standard RSJ / Skocpol–Beasley–Tinkham hotspot model). By contrast, the Gorter–Casimir factor $(T/T_c)^4$ governs *sub-gap microwave quasiparticle absorption* at finite $\omega$ and would produce an unphysical diverging normal resistance $R_n \propto (T_c/T)^4$ as $T \to 0$ in a DC transport simulation.
- **Extensibility:** `ConstitutiveModel` classes must still expose a method/hook `normal_conductivity(T)` (defaulting to constant $1/\rho_N$, with optional linear-in-$T$ or custom callable override via `MaterialParameters`).

### 2.3 2D Thin-Film Continuity PDE & Variational Formulation
On the active 2D sample domain $\Omega \subset \mathbb{R}^2$ with local film thickness $d(x,y)$ (uniform $d$ by default):
$$\mathbf{E} = -\nabla\phi, \qquad \mathbf{J}(\mathbf{E}, T) = \mathbf{J}_n(\mathbf{E}, T) + \mathbf{J}_s(\mathbf{E}, T), \qquad \nabla \cdot \big(d\,\mathbf{J}(-\nabla\phi, T)\big) = 0 \quad \text{in } \Omega.$$

#### Boundary Conditions
The boundary $\partial\Omega$ is partitioned into three disjoint sets:
1. **Insulating boundaries ($\Gamma_{\text{ins}}$):** All exterior edges of the bridge and **all** boundaries of the transversal voltage arms (including their outer tips $\Gamma_{V^+}, \Gamma_{V^-}$, because an ideal voltmeter draws zero current):
   $$d\,\mathbf{J} \cdot \hat{\mathbf{n}} = 0 \quad \text{on } \Gamma_{\text{ins}},$$
   where $\hat{\mathbf{n}}$ is the outward unit normal.
2. **Drain terminal ($\Gamma_{\text{drain}}$, $I^-$ at $x = +L/2$):** Grounded Dirichlet reference:
   $$\phi = 0 \quad \text{on } \Gamma_{\text{drain}}.$$
3. **Source terminal ($\Gamma_{\text{src}}$, $I^+$ at $x = -L/2$):** Three selectable modes (`BiasMode`):
   - `"current_equipotential"` *(Default — physically realistic superconducting/gold contact pad)*: All nodes on $\Gamma_{\text{src}}$ share a single unknown scalar potential $\phi_{\text{src}}$, with total injected current fixed to $I_{\text{bias}}$:
     $$\phi|_{\Gamma_{\text{src}}} = \phi_{\text{src}} \in \mathbb{R}, \qquad \int_{\Gamma_{\text{src}}} (-d\,\mathbf{J} \cdot \hat{\mathbf{n}})\,ds = I_{\text{bias}}.$$
   - `"current_uniform"` *(Optional Neumann BC)*: Uniform sheet current injected along $\Gamma_{\text{src}}$ of length $W_{\text{src}}$:
     $$-d\,\mathbf{J} \cdot \hat{\mathbf{n}} = \frac{I_{\text{bias}}}{W_{\text{src}}} \quad \text{on } \Gamma_{\text{src}}.$$
   - `"voltage"` *(Optional Dirichlet BC)*: Fixed terminal voltage $V_{\text{bias}}$:
     $$\phi|_{\Gamma_{\text{src}}} = V_{\text{bias}}.$$

> **Sign Convention Check:** When $I_{\text{bias}} > 0$, current enters at $\Gamma_{\text{src}}$ ($x = -L/2$, where $\phi_{\text{src}} > 0$) and leaves at $\Gamma_{\text{drain}}$ ($x = +L/2$, where $\phi = 0$). Thus $\mathbf{E} = -\nabla\phi$ points predominantly in $+x$, $\mathbf{J}$ points in $+x$, and $V = \phi(V^+) - \phi(V^-) > 0$ when $V^+$ is upstream ($x = -L_v/2$) of $V^-$ ($x = +L_v/2$).

#### Strictly Convex Energy Functional, Weak Form & Hessian
Every v1 constitutive model derives from a strictly convex scalar potential density $W(|\mathbf{E}|, T)$ such that $\nabla_{\mathbf{E}} W(|\mathbf{E}|, T) = \mathbf{J}(\mathbf{E}, T) = \sigma_{\text{eff}}(|\mathbf{E}|, T)\,\mathbf{E}$.

- **Energy functional** (for `"current_equipotential"`, where $v_{\text{src}}$ is the shared scalar DOF on $\Gamma_{\text{src}}$):
  $$\mathcal{F}[\phi] = \int_\Omega d\,W(|-\nabla\phi|, T)\,dA - I_{\text{bias}}\,\phi_{\text{src}}.$$
  For `"current_uniform"`, replace $-I_{\text{bias}}\,\phi_{\text{src}}$ with $-\int_{\Gamma_{\text{src}}} \frac{I_{\text{bias}}}{W_{\text{src}}}\phi\,ds$. For `"voltage"`, omit the linear source term and enforce $\phi|_{\Gamma_{\text{src}}} = V_{\text{bias}}$ strongly.
- **First variation (residual / weak form)** for admissible test function $v$ ($v|_{\Gamma_{\text{drain}}} = 0$, $v|_{\Gamma_{\text{src}}} = v_{\text{src}}$ for equipotential, $v|_{\Gamma_{\text{src}}} = 0$ for voltage mode):
  $$R[\phi; v] \equiv \delta\mathcal{F}[\phi; v] = \int_\Omega d\,\sigma_{\text{eff}}(|\nabla\phi|, T)\,\nabla\phi \cdot \nabla v\,dA - I_{\text{bias}}\,v_{\text{src}} = 0.$$
- **Second variation (exact tangent stiffness / Hessian bilinear form):**
  $$a_T(\phi; u, v) \equiv \delta^2\mathcal{F}[\phi; u, v] = \int_\Omega d\,(\nabla v)^T\,\mathbf{D}(-\nabla\phi, T)\,(\nabla u)\,dA,$$
  where $\mathbf{D}(\mathbf{E}, T) = \frac{\partial \mathbf{J}}{\partial \mathbf{E}}(\mathbf{E}, T) = \nabla_{\mathbf{E}}^2 W(|\mathbf{E}|, T)$ is $2\times 2$ symmetric positive definite (SPD) everywhere. Because $\mathbf{D}$ is strictly SPD and $\Gamma_{\text{drain}}$ fixes the gauge, $\mathcal{F}[\phi]$ is **strictly convex** and admits a **unique global minimum** for any temperature distribution $T(x,y)$ and any bias.

---

### 2.4 Exact Constitutive Equations

#### Critical Current Temperature Scaling $J_c(T)$
Let $t = T / T_c$. For $T \ge T_c$, $J_c(T) = 0$. For $T < T_c$:
- `"gl"` *(Default Ginzburg–Landau near-$T_c$ scaling)*: $J_c(T) = J_{c0}\,\max(0, 1 - t)^{\gamma}$ with default $\gamma = 1.5$.
- `"bardeen"` *(Bardeen/depairing full-range approximation)*: $J_c(T) = J_{c0}\,\max(0, 1 - t^2)^{3/2}$.
- `"linear"`: $J_c(T) = J_{c0}\,\max(0, 1 - t)$.
*(Note: When $T(x,y) < 0$ is ever passed erroneously, thermal/geometry validation must reject non-physical temperatures $T \le 0$; if $0 < T < T_c$, the formulas above apply smoothly.)*

#### Model 1: `SmoothTwoFluidModel` *(Default)*
Regularized parallel normal + saturating supercurrent model with regularization electric field $E_0 > 0$:
$$s = \sqrt{|\mathbf{E}|^2 + E_0^2},$$
$$\mathbf{J}_n(\mathbf{E}, T) = \sigma_n(T)\,\mathbf{E}, \qquad \mathbf{J}_s(\mathbf{E}, T) = J_c(T)\,\frac{\mathbf{E}}{s}, \qquad \sigma_{\text{eff}}(|\mathbf{E}|, T) = \sigma_n(T) + \frac{J_c(T)}{s},$$
$$W(|\mathbf{E}|, T) = \frac{1}{2}\sigma_n(T)|\mathbf{E}|^2 + J_c(T)(s - E_0),$$
$$\mathbf{D}(\mathbf{E}, T) = \left(\sigma_n(T) + \frac{J_c(T)}{s}\right)\mathbf{I}_2 - \frac{J_c(T)}{s^3}\,\mathbf{E}\mathbf{E}^T.$$
- **Default regularization:** If `e0` is not explicitly provided, set scale-invariant $E_0 = \epsilon_{\text{reg}} \cdot \rho_N J_{c0}$ with `e0_ratio: float = 1e-3`.
- **SPD check:** Eigenvalues of $\mathbf{D}$ are $\lambda_\perp = \sigma_n + J_c/s > 0$ and $\lambda_\parallel = \sigma_n + J_c E_0^2/s^3 > 0$. Smooth $C^\infty$ at $\mathbf{E} = \mathbf{0}$.

#### Model 2: `PowerLawTwoFluidModel`
Flux-creep power-law supercurrent channel ($n \ge 1$, criterion field $E_c > 0$, regularization $E_0 > 0$) in parallel with normal channel:
$$s = \sqrt{|\mathbf{E}|^2 + E_0^2},$$
$$\mathbf{J}_n(\mathbf{E}, T) = \sigma_n(T)\,\mathbf{E}, \qquad \mathbf{J}_s(\mathbf{E}, T) = J_c(T)\,E_c^{-1/n}\,s^{(1/n)-1}\,\mathbf{E},$$
$$\sigma_{\text{eff}}(|\mathbf{E}|, T) = \sigma_n(T) + J_c(T)\,E_c^{-1/n}\,s^{(1/n)-1},$$
$$W(|\mathbf{E}|, T) = \frac{1}{2}\sigma_n(T)|\mathbf{E}|^2 + J_c(T)\,E_c^{-1/n}\,\frac{s^{1 + 1/n} - E_0^{1 + 1/n}}{1 + 1/n},$$
$$\mathbf{D}(\mathbf{E}, T) = \sigma_n(T)\,\mathbf{I}_2 + J_c(T)\,E_c^{-1/n}\,s^{(1/n)-1}\left[\mathbf{I}_2 + \left(\frac{1}{n} - 1\right)\frac{\mathbf{E}\mathbf{E}^T}{s^2}\right].$$
- **Defaults:** `n: float = 10.0` (must satisfy `n >= 1.0`), `ec: float = 1e-4` V/m, and `e0 = e0_ratio * ec` with `e0_ratio: float = 1e-3` when `e0 is None`.
- **SPD check:** For $n \ge 1$, $\lambda_\perp = \sigma_n + J_c E_c^{-1/n} s^{(1/n)-1} > 0$ and $\lambda_\parallel = \sigma_n + J_c E_c^{-1/n} s^{(1/n)-3}(E_0^2 + |\mathbf{E}|^2/n) > 0$.

#### Model 3: `LinearBolometricModel` *(Comparison / Benchmark Model)*
Purely linear ohmic model with a smooth resistive transition of width $\Delta T_c > 0$ centered at $T_c$:
$$\rho_{\text{floor}} = \text{floor\_ratio}\,\rho_{N0}, \qquad \rho(T) = \rho_{\text{floor}} + \frac{\rho_N(T) - \rho_{\text{floor}}}{2}\left[1 + \tanh\!\left(\frac{T - T_c}{\Delta T_c}\right)\right],$$
$$\sigma(T) = \frac{1}{\rho(T)}, \qquad \mathbf{J}_s = \mathbf{0}, \qquad \mathbf{J}_n = \sigma(T)\,\mathbf{E}, \qquad W = \frac{1}{2}\sigma(T)|\mathbf{E}|^2, \qquad \mathbf{D} = \sigma(T)\,\mathbf{I}_2.$$
- **Defaults:** `transition_width: float = 0.2` K, `floor_ratio: float = 1e-6` (keeps linear stiffness matrix well-conditioned below $T_c$). Converges in 1 Newton iteration.

---

### 2.5 Prescribed Temperature Models (`thermal.py`)
All temperature models compute $T(x, y) = T_0 + \Delta T(x, y; x_L, y_L)$:
1. **`LorentzianLaser`** *(Default initial profile)*:
   $$\Delta T(x, y; x_L, y_L) = \frac{\Delta T_{\max}}{1 + \dfrac{(x - x_L)^2 + (y - y_L)^2}{r_0^2}},$$
   where $\Delta T_{\max}$ (`delta_T_max`, in K) is peak temperature rise and $r_0$ (`radius`, in m) is the Half-Width at Half-Maximum (HWHM; FWHM $= 2 r_0$).
2. **`GaussianLaser`**:
   $$\Delta T(x, y; x_L, y_L) = \Delta T_{\max} \exp\!\left(-\frac{(x - x_L)^2 + (y - y_L)^2}{2\sigma_r^2}\right),$$
   with helper classmethods `from_hwhm(delta_T_max, hwhm)` ($\sigma_r = \text{hwhm} / \sqrt{2\ln 2}$) and `from_fwhm(delta_T_max, fwhm)` ($\sigma_r = \text{fwhm} / (2\sqrt{2\ln 2})$).
3. **`UniformTemperature`**: $\Delta T(x, y; x_L, y_L) = \Delta T_{\max}$ everywhere (independent of $x_L, y_L$; used for analytical benchmarks and dark-state baseline when $\Delta T_{\max} = 0$).
4. **`CallableThermalModel`**: Wraps any user function `fn(x, y, x_L, y_L) -> delta_T` (returning array of same shape as `x`, `y` in Kelvin).

---

### 2.6 Quasi-Static kHz Lock-In Response
Because typical thin-film thermal relaxation times ($\tau_{\text{th}} \sim \text{ns}\text{–}\mu\text{s}$) are much shorter than kHz optical modulation periods ($1/f_{\text{mod}} \sim 0.1\text{–}1\text{ ms}$), the temperature field and DC transport follow the laser modulation quasi-statically:
1. **Chopped modulation (`modulation="chopped"`):** Optical chopper switches laser between OFF ($\Delta T = 0$, $V_{\text{dark}}$) and ON ($\Delta T = \Delta T_{\max}$, $V_{\text{on}}$) at duty cycle 50%:
   - $\Delta V_{\text{pp}} = V_{\text{on}} - V_{\text{dark}}$.
   - Lock-in conventions (`LockInConvention`):
     - `"peak_to_peak"`: $V_{\text{lockin}} = V_{\text{on}} - V_{\text{dark}}$.
     - `"fundamental_amp"`: First Fourier cosine harmonic amplitude of square wave, $\frac{2}{\pi}(V_{\text{on}} - V_{\text{dark}})$.
     - `"fundamental_rms"`: Lock-in RMS readout of first harmonic, $\frac{\sqrt{2}}{\pi}(V_{\text{on}} - V_{\text{dark}})$.
2. **Sinusoidal modulation (`modulation="sinusoidal"`):** Laser power varies as $P(t) = P_{\text{dc}} + P_{\text{ac}}\cos(\omega t)$ so instantaneous peak temperature rise is $\Delta T(\theta) = \Delta T_{\text{dc}} + \Delta T_{\text{ac}}\cos(\theta)$ for $\theta \in [0, \pi]$ (exploiting even symmetry $V(\theta) = V(-\theta)$). Using $M$ Gauss–Chebyshev / midpoint phase samples $\theta_m = \frac{\pi (m + 0.5)}{M}$ ($m = 0,\dots,M-1$), the $k$-th harmonic Fourier coefficient is:
   $$V_{k,\text{amp}} = \frac{2}{M} \sum_{m=0}^{M-1} V(\Delta T(\theta_m))\,\cos(k\theta_m) \quad (k \ge 1), \qquad V_{0,\text{dc}} = \frac{1}{M}\sum_{m=0}^{M-1} V(\Delta T(\theta_m)),$$
   with RMS output $V_{k,\text{rms}} = V_{k,\text{amp}} / \sqrt{2}$ when `convention="fundamental_rms"`. Warm-start each phase step from the previous phase step for speed.

---

### 2.7 Default Material Presets (SI Units) & Analytical Reference Values
Provide three preset factories in `constitutive.py` (with `nbn_preset()` as the recommended default for examples/demos):

| Preset | $T_c$ [K] | $\rho_N$ [$\Omega\cdot\text{m}$] | $J_{c0}$ [$\text{A/m}^2$] | $d$ [m] | $R_\square = \rho_N/d$ [$\Omega/\square$] | $E_c^{\text{char}} = \rho_N J_{c0}$ [V/m] |
|---|---:|---:|---:|---:|---:|---:|
| `nbn_preset()` *(default)* | `10.0` | `1.0e-6` | `1.0e10` | `50.0e-9` | `20.0` | `1.0e4` |
| `nb_preset()` | `9.0` | `1.0e-7` | `5.0e10` | `50.0e-9` | `2.0` | `5.0e3` |
| `ybco_preset()` | `90.0` | `1.0e-6` | `3.0e10` | `100.0e-9` | `10.0` | `3.0e4` |

**Verified Dark Benchmark Numbers for `nbn_preset()` on Default 4-Wire Bridge ($W = 4\,\mu\text{m}$, $L_v = 8\,\mu\text{m}$, $L = 12\,\mu\text{m}$, $d = 50\text{ nm}$, $\gamma = 1.5$) at $T_0 = 8.0\text{ K}$:**
- Reduced temperature $1 - T_0/T_c = 0.2 \implies J_c(8.0\text{ K}) = 10^{10} \times 0.2^{1.5} \approx 8.94427 \times 10^8\text{ A/m}^2$.
- Bridge cross-section $A = W d = 2.0 \times 10^{-13}\text{ m}^2 \implies I_c(8.0\text{ K}) = J_c A \approx 178.89\,\mu\text{A}$.
- Normal resistance between voltage taps (1D nominal, ignoring small tap-corner shunting): $R_{N,v} = R_\square (L_v / W) = 40.0\,\Omega$; total bridge normal resistance $R_{N,\text{tot}} = 60.0\,\Omega$.
- Regularization field $E_0 = 10^{-3} \rho_N J_{c0} = 10.0\text{ V/m}$ (so subcritical dark voltage over $L_v = 8\,\mu\text{m}$ at $I = 0.5\,I_c$ is $V \approx E_0/\sqrt{3}\cdot L_v / \dots \approx 46\,\mu\text{V}$, and with $\epsilon_{\text{reg}} = 10^{-4}$ it drops $10\times$ to $\sim 4.6\,\mu\text{V}$).

---

## 3. 4-Wire Bridge Geometry & Grid Conventions

### 3.1 Physical Geometry & ASCII Layout
The origin $(x, y) = (0, 0)$ sits at the geometric center of the main current-carrying bridge:
```text
                        y = +W/2 + l_v
                     V+                V-       (Insulating probe tips: J·n = 0)
                   +----+            +----+     <-- width w_v (e.g. 1.0 um)
                   |    |            |    |         length l_v (e.g. 3.0 um)
                   |    |            |    |
    x = -L/2       |    |   x = 0    |    |        x = +L/2
I+  +--------------+----+------------+----+--------------+  I-
    |  (src, φ=φ_s)            L            (drain, φ=0) |  W (e.g. 4.0 um)
    +----------------------------------------------------+
                   ^                 ^
               x = -L_v/2        x = +L_v/2     (tap center separation L_v = 8.0 um)
```
When `tap_side == "both"`, symmetric voltage taps extend both upward ($+y$) and downward ($-y$); the primary voltage pair (`probe_pos`, `probe_neg`) defaults to the top tips, while `"V_bottom_pos"` and `"V_bottom_neg"` are stored in `aux_probes`.

### 3.2 Default 4-Wire Bridge Dimensions
Chosen so every boundary aligns cleanly on grid lines at default spacing `dx = dy = 0.25e-6` ($0.25\,\mu\text{m}$, as well as $0.125\,\mu\text{m}$ or $0.1\,\mu\text{m}$):

| Parameter | Symbol | Default Value (SI) | Default ($\mu\text{m}$ / nm) | Grid Cells (at $0.25\,\mu\text{m}$) |
|---|---|---:|---:|---:|
| Bridge total length | `L` | `12.0e-6` | `12.0 um` | `48` along $x$ ($x \in [-6, +6]$) |
| Bridge width | `W` | `4.0e-6` | `4.0 um` | `16` along $y$ ($y \in [-2, +2]$) |
| Voltage tap separation (center-to-center) | `L_v` | `8.0e-6` | `8.0 um` | `32` between centers ($x = \pm 4.0$) |
| Voltage tap width | `tap_width` ($w_v$) | `1.0e-6` | `1.0 um` | `4` along $x$ ($[-4.5, -3.5], [+3.5, +4.5]$) |
| Voltage tap length (from bridge edge) | `tap_length` ($\ell_v$) | `3.0e-6` | `3.0 um` | `12` along $y$ ($[+2, +5]$) |
| Film thickness | `thickness` ($d$) | `50.0e-9` | `50 nm` | 2D thin film |
| Grid spacing | `dx`, `dy` | `0.25e-6` | `0.25 um` | `nx = 48`, `ny = 28` (`864` active cells) |

> **Why Transversal Voltage Lines Matter Physically:**
> 1. Voltage taps carry **zero net current** ($\int_{\text{tip}} \mathbf{J}\cdot\hat{\mathbf{n}}\,ds = 0$), so current lines remain inside the main bridge except for minor current spreading ("shunting") into the T-junction corner of width $w_v$.
> 2. Consequently, $V = \phi(V^+) - \phi(V^-)$ measures the true 4-wire voltage drop across the active segment $[-L_v/2, +L_v/2]$ free of contact resistance at $I^+, I^-$, and exhibits realistic spatial selectivity (hotspots outside $[-L_v/2, +L_v/2]$ produce negligible $V_{4w}$ unless they cause heating inside the probe span).

### 3.3 Grid Alignment & Array Layout Conventions (STRICT)
1. **Axis Ordering:** All 2D grid arrays use **row = $y$ (axis 0), column = $x$ (axis 1)** so they match `np.meshgrid(x, y, indexing="xy")` and `matplotlib.imshow(..., origin="lower")`:
   - `x_nodes`: 1D float64 array of length `nx + 1`, monotonically increasing from `x0` to `x0 + nx * dx`.
   - `y_nodes`: 1D float64 array of length `ny + 1`, monotonically increasing from `y0` to `y0 + ny * dy`.
   - `mask`: 2D `bool` array of shape **`(ny, nx)`**. `mask[iy, ix] == True` means cell `[x_nodes[ix], x_nodes[ix+1]] x [y_nodes[iy], y_nodes[iy+1]]` is superconducting/conducting film; `False` is vacuum/substrate.
   - Element-centered 2D output fields (`T`, `Ex`, `Ey`, `E_mag`, `Jx`, `Jy`, `J_mag`, `Jsx`, `Jsy`, `Js_mag`, `Jnx`, `Jny`, `Jn_mag`, `dissipation`): shape **`(ny, nx)`**, **`np.nan` everywhere `~mask`**.
   - Nodal 2D output field `phi`: shape **`(ny + 1, nx + 1)`**, **`np.nan` at inactive nodes** (nodes not belonging to any active cell in `mask`).
2. **Grid Construction in `four_wire_bridge`:**
   - Compute `nx = max(6, round(L / dx))`, `dx_actual = L / nx`. Adjust `ny_bridge = max(2, round(W / dy))`, `dy_actual = W / ny_bridge` so the bridge width $W$ and length $L$ are **exact** on the grid (`x` spans `[-L/2, +L/2]`, main bridge `y` spans `[-W/2, +W/2]`).
   - Place tap cells using cell centers `(xc, yc)` falling inside `[x_center - tap_width/2, x_center + tap_width/2]` (with exact tolerance `1e-12 * dx_actual`) and `y_tip` extending by `ny_tap = max(2, round(tap_length / dy_actual))` rows beyond `±W/2`. Verify that each tap has at least 2 cells in width (`tap_width >= 1.5 * dx_actual` or raise `ValueError`) and 2 cells in length.
3. **Spatially Inhomogeneous Material Maps:**
   `SampleGeometry` supports optional 2D `(ny, nx)` arrays `Tc_map`, `Jc0_map`, `rho_n_map`, and `thickness_map` (overriding scalar material values where provided), plus helper methods `with_defect(...)` and `with_inhomogeneity(...)`. Any negative/NaN values inside `mask` must raise `ValueError`.
4. **Mandatory Geometry Validation (`__post_init__`):**
   - `mask` must be 2D boolean with at least 1 active cell.
   - `source_nodes` and `drain_nodes` must be boolean arrays of shape `(ny + 1, nx + 1)`, non-empty, strictly containing only active nodes, and **disjoint** (`~np.any(source_nodes & drain_nodes)`).
   - **Topological connectivity:** Using BFS/connected components (`scipy.sparse.csgraph.connected_components`) on the active cell adjacency graph (edge-sharing cells), verify that all active cells form a single connected component (or at minimum that every source node, drain node, and probe point/segment belongs to the **same** connected component).
   - **Probes inside active domain:** For every `ProbeSpec`, if `kind == "point"`, `(x, y)` must lie within an active cell (within `1e-12` boundary tolerance); if `kind == "segment"`, at least one boundary edge / active cell intersects the segment or coincides with its active boundary nodes.

---

## 4. Numerical Discretization & Solver Algorithm

### 4.1 Q1 Bilinear Finite Elements (Why Not a Resistor Grid?)
A naive 4-neighbor finite-difference resistor network evaluates $|E_x|$ on horizontal links and $|E_y|$ on vertical links independently, introducing $\sim\sqrt{2}$ directional anisotropy in $|\mathbf{E}|$ when current flows diagonally around a hot spot. **Q1 bilinear quadrilateral finite elements** evaluate the full 2D vector $\mathbf{E} = -\nabla \phi = (E_x, E_y)^T$ at quadrature points, preserving exact rotational isotropy of the nonlinear $|\mathbf{E}|$-dependent conductivity and exact current conservation.

#### Local Element Geometry & Ordering
Let active cell $e \in \{0, \dots, N_e - 1\}$ correspond to grid indices `(iy, ix)` with size $\Delta x \times \Delta y$.
- **Exact CCW Local Node Ordering:**
  - Local node `0`: `(iy,     ix    )` $\leftrightarrow (\xi, \eta) = (-1, -1)$
  - Local node `1`: `(iy,     ix + 1)` $\leftrightarrow (\xi, \eta) = (+1, -1)$
  - Local node `2`: `(iy + 1, ix + 1)` $\leftrightarrow (\xi, \eta) = (+1, +1)$
  - Local node `3`: `(iy + 1, ix    )` $\leftrightarrow (\xi, \eta) = (-1, +1)$
- **Q1 Shape Functions on $[-1, 1]^2$:**
  $$N_a(\xi, \eta) = \frac{1}{4}(1 + \xi_a \xi)(1 + \eta_a \eta), \qquad a \in \{0, 1, 2, 3\}.$$
- **Physical Gradients** (exact diagonal Jacobian $J = \text{diag}(\Delta x / 2, \Delta y / 2)$, $\det J = \Delta x \Delta y / 4$):
  $$\frac{\partial N_a}{\partial x}(\xi, \eta) = \frac{2}{\Delta x}\,\frac{\xi_a (1 + \eta_a \eta)}{4}, \qquad \frac{\partial N_a}{\partial y}(\xi, \eta) = \frac{2}{\Delta y}\,\frac{\eta_a (1 + \xi_a \xi)}{4}.$$
- **2×2 Gauss–Legendre Quadrature:**
  Four quadrature points $(\xi_q, \eta_q) = (\pm 1/\sqrt{3}, \pm 1/\sqrt{3})$ with equal physical area weight $w_q = \Delta x \Delta y / 4$ ($\sum_{q=0}^3 w_q = \Delta x \Delta y$).
  Precompute:
  - Constant gradient matrices $\mathbf{G}_x \in \mathbb{R}^{4 \times 4}$ (`G_x[q, a] = dNa/dx(xi_q, eta_q)`) and $\mathbf{G}_y \in \mathbb{R}^{4 \times 4}$ (`G_y[q, a] = dNa/dy(xi_q, eta_q)`).
  - Physical coordinates `(X_gauss, Y_gauss)` of shape `(N_e, 4)` so $T(x, y)$ is evaluated directly at all $4 N_e$ quadrature points.

### 4.2 Exact DOF Reduction via Prolongation Matrix $\mathbf{P}$
Number only **active** grid nodes $0, \dots, N_{\text{act}} - 1$. Let $\boldsymbol{\phi}_{\text{act}} \in \mathbb{R}^{N_{\text{act}}}$ be the active nodal potentials and $\mathbf{u} \in \mathbb{R}^{N_{\text{dof}}}$ be the unconstrained (reduced) DOFs:
1. **Drain Dirichlet elimination ($\Gamma_{\text{drain}}$):** Always set $\phi|_{\Gamma_{\text{drain}}} = 0$.
2. **Source mapping by `BiasMode`:**
   - `"current_equipotential"`: All non-drain active nodes *not* on $\Gamma_{\text{src}}$ get individual DOFs; all nodes on $\Gamma_{\text{src}}$ map to **one** shared scalar DOF `u[src_dof_idx]` $= \phi_{\text{src}}$. Construct sparse binary prolongation matrix $\mathbf{P} \in \{0, 1\}^{N_{\text{act}} \times N_{\text{dof}}}$ such that $\boldsymbol{\phi}_{\text{act}} = \mathbf{P}\mathbf{u}$.
     - Reduced functional: $\mathcal{F}_{\text{red}}(\mathbf{u}) = \mathcal{F}_{\text{free}}(\mathbf{P}\mathbf{u}) - I_{\text{bias}}\,u_{\text{src}}$.
     - Reduced gradient: $\mathbf{g}_{\text{red}} = \mathbf{P}^T \mathbf{g}_{\text{act}} - I_{\text{bias}}\,\mathbf{e}_{\text{src}}$.
     - Reduced Hessian: $\mathbf{K}_{\text{red}} = \mathbf{P}^T \mathbf{K}_{\text{act}} \mathbf{P}$ (strictly SPD, same sparsity for every Newton step).
   - `"current_uniform"`: $\mathbf{P}$ maps every non-drain active node to its own DOF (1-to-1 identity minus drain columns). External load vector $\mathbf{f}_{\text{ext}} \in \mathbb{R}^{N_{\text{act}}}$ accumulates edge-length-weighted Neumann flux $\int_{\Gamma_{\text{src}}} \frac{I_{\text{bias}}}{W_{\text{src}}} N_a\,ds$, so $\mathbf{g}_{\text{red}} = \mathbf{P}^T(\mathbf{g}_{\text{act}} - \mathbf{f}_{\text{ext}})$.
   - `"voltage"`: Exclude both $\Gamma_{\text{drain}}$ ($\phi = 0$) and $\Gamma_{\text{src}}$ ($\phi = V_{\text{bias}}$) from $\mathbf{u}$; write $\boldsymbol{\phi}_{\text{act}} = \mathbf{P}\mathbf{u} + \boldsymbol{\phi}_{\text{dir}}$, where $\boldsymbol{\phi}_{\text{dir}}$ equals $V_{\text{bias}}$ on $\Gamma_{\text{src}}$ and $0$ elsewhere. Then $\mathbf{g}_{\text{red}} = \mathbf{P}^T \mathbf{g}_{\text{act}}$ and $\mathbf{K}_{\text{red}} = \mathbf{P}^T \mathbf{K}_{\text{act}} \mathbf{P}$.

### 4.3 Vectorized Element Assembly (Zero Python Loops over Elements)
Given $\boldsymbol{\phi}_{\text{act}}$ and local element connectivity `elem_nodes` of shape `(N_e, 4)`:
1. Gather $\boldsymbol{\phi}_e = \boldsymbol{\phi}_{\text{act}}[\text{elem\_nodes}]$ of shape `(N_e, 4)`.
2. Compute electric field at all Gauss points via single matrix multiplies:
   $$E_x = -(\boldsymbol{\phi}_e \, \mathbf{G}_x^T), \qquad E_y = -(\boldsymbol{\phi}_e \, \mathbf{G}_y^T) \qquad \text{shape } (N_e, 4).$$
3. Evaluate constitutive law once vectorized across all `(N_e, 4)` entries to get `W`, `Jx`, `Jy`, `Dxx`, `Dxy`, `Dyy` of shape `(N_e, 4)`.
4. Compute total energy: $\mathcal{F}_{\text{free}} = \sum_{e,q} d_e\,w_q\,W_{e,q}$.
5. Compute element residual vectors $\mathbf{r}_e \in \mathbb{R}^{N_e \times 4}$:
   $$\mathbf{r}_e = -\sum_{q=0}^3 d_e\,w_q \Big( J_{x;e,q}\,\mathbf{G}_x[q,:] + J_{y;e,q}\,\mathbf{G}_y[q,:] \Big)$$
   *(sign verification: since $\mathbf{E} = -\nabla\phi$, $\partial W / \partial \phi_{e,a} = -\mathbf{J}\cdot\nabla N_a = +\sigma_{\text{eff}}\nabla\phi\cdot\nabla N_a$, matching $\delta\mathcal{F}/\delta\phi$).*
   Assemble $\mathbf{g}_{\text{act}}$ using `np.bincount(elem_nodes.ravel(), weights=r_e.ravel(), minlength=N_act)`.
6. Compute element stiffness matrices $\mathbf{K}_e \in \mathbb{R}^{N_e \times 4 \times 4}$:
   $$K_{e, ab} = \sum_{q=0}^3 d_e\,w_q \Big( G_{x;q,a} D_{xx;e,q} G_{x;q,b} + G_{x;q,a} D_{xy;e,q} G_{y;q,b} + G_{y;q,a} D_{xy;e,q} G_{x;q,b} + G_{y;q,a} D_{yy;e,q} G_{y;q,b} \Big)$$
   and assemble sparse COO/CSR matrix $\mathbf{K}_{\text{act}}$ from precomputed `(row_idx, col_idx)` arrays of length `16 * N_e`.

### 4.4 Damped Newton–Raphson, Line Search & Homotopy Continuation
For a fixed thermal field and bias:
1. **Zero-bias / trivial state guard:** If $I_{\text{bias}} = 0$ (or $V_{\text{bias}} = 0$) and constitutive law has $W(0) = 0$, $\mathbf{u} = \mathbf{0}$ is already exact ($\|\mathbf{g}_{\text{red}}\| = 0$); return immediately in 0 iterations with `converged=True`.
2. **Initial Guess:** Use `initial_phi` (if provided from warm start, projected via $\mathbf{u}_0 = \mathbf{P}_{\text{inv}} \boldsymbol{\phi}_{\text{init}}$), otherwise solve a single **linear ohmic seed** using $\sigma_{\text{seed}} = \sigma_n + J_c / E_0^{\text{seed}}$ (or $\mathbf{u}_0 = \mathbf{0}$).
3. **Reference Scaling (Scale-Invariant Stopping Criteria):**
   Compute characteristic current scale $I_{\text{scale}} = \max(|I_{\text{bias}}|, I_{c,\text{typ}}, \sigma_N W d E_0, 10^{-15})$ (or $\sigma_N W d |V_{\text{bias}}|/L$ in voltage mode) and characteristic voltage scale $V_{\text{scale}} = \max(|\phi_{\text{src}}|, R_N |I_{\text{bias}}|, E_0 L, 10^{-15})$.
   Converged when **both**:
   $$\|\mathbf{g}_{\text{red}}\|_\infty \le \text{rtol} \cdot I_{\text{scale}} + \text{atol} \qquad \text{and} \qquad \|\Delta \mathbf{u}\|_\infty \le \text{step\_rtol} \cdot V_{\text{scale}} + \text{step\_atol}$$
   (with first check alone sufficient on initial step if $\|\mathbf{g}_{\text{red}}\|_\infty \le \text{atol\_strict}$).
4. **Linear Step & Regularization Fallback:**
   Solve $\mathbf{K}_{\text{red}}\,\Delta\mathbf{u} = -\mathbf{g}_{\text{red}}$ using `scipy.sparse.linalg.spsolve`. Verify descent direction: $\text{slope} = \mathbf{g}_{\text{red}}^T \Delta\mathbf{u} < 0$. If `spsolve` yields NaN/Inf or non-descent (ill-conditioned tangent), apply diagonal Levenberg–Marquardt shift $\mathbf{K}_{\text{red}} + \lambda \operatorname{diag}(\mathbf{K}_{\text{red}})$ with increasing $\lambda \in \{10^{-8}, 10^{-6}, 10^{-4}, 10^{-2}\}$ until descent is restored.
5. **Armijo Backtracking Line Search on $\mathcal{F}_{\text{red}}(\mathbf{u})$:**
   Start $\alpha = 1.0$. Accept first $\alpha = 0.5^k$ ($k = 0,\dots,25$) satisfying:
   $$\mathcal{F}_{\text{red}}(\mathbf{u} + \alpha\,\Delta\mathbf{u}) \le \mathcal{F}_{\text{red}}(\mathbf{u}) + c_1\,\alpha\,\mathbf{g}_{\text{red}}^T\Delta\mathbf{u}, \qquad c_1 = 10^{-4}.$$
6. **Homotopy Continuation on $E_0$ (`use_continuation=True`):**
   When cold-starting (`initial_phi is None`) in strongly nonlinear regimes ($E_0 \ll \rho_N J_{c0}$):
   If direct Newton does not converge cleanly or if $E_0 < 0.05\,\rho_N J_{c0}$, construct a geometric continuation ladder $E_0^{(0)} > E_0^{(1)} > \dots > E_0^{\text{target}}$ starting at $E_0^{(0)} = 0.1\,\rho_N J_{c0}$ with factor `0.1` per stage, solving each stage to loose tolerance `max(10 * rtol, 1e-4)` and polishing the final target stage to full tolerance (`rtol`, `atol`).
7. **Warm-Starting in Scans (`SLMSimulator.scan`):**
   Traverse 2D raster grids in **serpentine order** (even `iy` rows left-to-right, odd `iy` rows right-to-left) so consecutive laser positions are adjacent by one grid step $\Delta x_L$ or $\Delta y_L$, passing `previous_result.phi` as `initial_phi`. Typically converges in 2–5 Newton iterations with no continuation needed.

### 4.5 Post-Processing & Probe Evaluation
- **Cell-center field reconstruction:** Evaluate $\mathbf{E}, \mathbf{J}_s, \mathbf{J}_n, \mathbf{J}$ at cell centers $(\xi=0, \eta=0)$ across all active elements; scatter into `(ny, nx)` arrays initialized with `np.nan` outside `mask`.
- **Point probe `ProbeSpec(kind="point", x=..., y=...)`:** Locate containing active cell `(iy, ix)`, compute local $(\xi, \eta) \in [-1, 1]^2$, and return exact Q1 bilinear interpolation $\sum_{a=0}^3 N_a(\xi, \eta)\,\phi_a$.
- **Segment / Tap-tip probe `ProbeSpec(kind="segment", x1=..., y1=..., x2=..., y2=...)`:** Sample/integrate along the line segment using exact Q1 element interpolation (trapezoidal / Gauss quadrature along active intersections, equal to edge-length-weighted mean of nodal values along aligned tap-tip edges). Note that on a zero-current voltage arm tip, $\phi$ is nearly uniform along the tip width, so tip average and tip midpoint agree closely; exposing `ProbeSpec` lets users inspect either.

---

## 5. Package Layout & Dependencies

### 5.1 Dependencies (`pyproject.toml`)
- Build system: `setuptools >= 68` (or `hatchling`), `src/` layout.
- Python: `>= 3.11` (compatible with Python 3.11–3.15).
- Core dependencies: `numpy >= 1.26`, `scipy >= 1.12`.
- Optional/standard dependencies: `matplotlib >= 3.8`, `joblib >= 1.3` (include in core `dependencies` for convenience since SLM workflows routinely plot and parallelize scans, or expose `[dev]` with `pytest >= 8.0`). Include `pytest >= 8.0` in `[project.optional-dependencies].dev`.

### 5.2 Directory Tree
```text
SLM simulator/
├── PROJECT_PLAN.md                 # This specification
├── pyproject.toml                  # Package metadata & pytest config
├── src/
│   └── slm_sim/
│       ├── __init__.py             # Public API exports
│       ├── types.py                # Shared type aliases, configs, result dataclasses
│       ├── geometry.py             # SampleGeometry, 4-wire bridge, defects/inhomogeneities
│       ├── thermal.py              # ThermalModel protocol, Lorentzian, Gaussian, callable
│       ├── constitutive.py         # ConstitutiveModel, two-fluid & bolometric laws, presets
│       ├── solver.py               # FEMMeshData, TransportSolver (Q1-FEM + Newton + homotopy)
│       ├── measurement.py          # Voltage extraction, flux & conservation diagnostics
│       ├── scanner.py              # SLMSimulator: evaluate(), scan(), iv_curve(), lockin_*()
│       └── plotting.py             # Visualization suite (fields, SLM maps, IV curves)
├── tests/
│   ├── test_geometry.py
│   ├── test_thermal.py
│   ├── test_constitutive.py
│   ├── test_solver_physics.py
│   ├── test_scanner.py
│   └── test_plotting.py
└── examples/
    ├── single_spot_demo.py
    └── slm_raster_scan_demo.py
```

---

## 6. Exhaustive Module-by-Module Function & Class Prototypes

> **Rule for Coding Agent:** Implement every module, class, method, function, parameter name, type annotation, and default value below verbatim (adding private helpers prefixed with `_` as needed). All physical values are strictly in **SI units** (`m`, `K`, `A`, `V`, `Ohm*m`, `A/m^2`, `V/m`, `W/m^3`).

---

### 6.1 `slm_sim/types.py`
```python
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

BiasMode = Literal["current_equipotential", "current_uniform", "voltage"]
TapSide = Literal["top", "bottom", "both"]
JcScaling = Literal["gl", "bardeen", "linear"]
LockInModulation = Literal["chopped", "sinusoidal"]
LockInConvention = Literal["peak_to_peak", "fundamental_amp", "fundamental_rms"]


@dataclass(frozen=True)
class ProbeSpec:
    """Definition of a voltage probe location on the sample.

    kind="point": evaluates Q1-interpolated potential at (x, y).
    kind="segment": evaluates length-averaged Q1-interpolated potential along (x1, y1)->(x2, y2).
    """

    name: str
    kind: Literal["point", "segment"] = "point"
    x: float | None = None
    y: float | None = None
    x1: float | None = None
    y1: float | None = None
    x2: float | None = None
    y2: float | None = None

    def __post_init__(self) -> None:
        """Validate required coordinates for the selected probe kind."""
        ...


@dataclass(frozen=True)
class MaterialParameters:
    """Scalar baseline superconducting and normal-state material properties (SI units)."""

    Tc: float
    rho_n: float
    Jc0: float
    thickness: float
    jc_scaling: JcScaling = "gl"
    jc_exponent: float = 1.5
    rho_n_fn: Callable[[FloatArray], FloatArray] | None = None

    def __post_init__(self) -> None:
        """Validate Tc > 0, rho_n > 0, Jc0 >= 0, thickness > 0, jc_exponent > 0."""
        ...

    @property
    def sigma_n(self) -> float:
        """Return baseline normal-state conductivity 1 / rho_n [S/m]."""
        ...

    @property
    def sheet_resistance(self) -> float:
        """Return baseline normal sheet resistance rho_n / thickness [Ohm/sq]."""
        ...

    @property
    def characteristic_field(self) -> float:
        """Return rho_n * Jc0 [V/m]."""
        ...


@dataclass(frozen=True)
class SolverConfig:
    """Configuration for the Q1-FEM nonlinear Newton-Raphson solver."""

    bias_mode: BiasMode = "current_equipotential"
    rtol: float = 1e-8
    atol: float = 1e-12
    step_rtol: float = 1e-9
    step_atol: float = 1e-12
    max_newton_iters: int = 80
    armijo_c1: float = 1e-4
    max_line_search_steps: int = 25
    use_continuation: bool = True
    continuation_factor: float = 0.1
    continuation_start_ratio: float = 0.1
    continuation_rtol: float = 1e-4
    lm_damping_levels: tuple[float, ...] = (0.0, 1e-8, 1e-6, 1e-4, 1e-2)

    def __post_init__(self) -> None:
        """Validate positive tolerances, iteration limits, and 0 < continuation_factor < 1."""
        ...


@dataclass(frozen=True)
class ConvergenceInfo:
    """Diagnostic metadata returned for every transport solve."""

    converged: bool
    iterations: int
    residual_abs: float
    residual_rel: float
    step_norm: float
    energy: float
    continuation_stages: int = 1
    used_warm_start: bool = False
    message: str = ""


@dataclass
class SimulationResult:
    """Complete physical output for a single thermal & bias evaluation."""

    x_L: float | None
    y_L: float | None
    T0: float
    bias_mode: BiasMode
    bias_value: float
    I_total: float
    V_source: float
    V_probes: float
    probe_potentials: dict[str, float]
    T: FloatArray                  # shape (ny, nx), np.nan outside mask
    phi: FloatArray                # shape (ny + 1, nx + 1), np.nan at inactive nodes
    Ex: FloatArray                 # shape (ny, nx), np.nan outside mask [V/m]
    Ey: FloatArray                 # shape (ny, nx), np.nan outside mask [V/m]
    E_mag: FloatArray              # shape (ny, nx), np.nan outside mask [V/m]
    Jx: FloatArray                 # shape (ny, nx), np.nan outside mask [A/m^2]
    Jy: FloatArray                 # shape (ny, nx), np.nan outside mask [A/m^2]
    J_mag: FloatArray              # shape (ny, nx), np.nan outside mask [A/m^2]
    Jsx: FloatArray                # shape (ny, nx), np.nan outside mask [A/m^2]
    Jsy: FloatArray                # shape (ny, nx), np.nan outside mask [A/m^2]
    Js_mag: FloatArray             # shape (ny, nx), np.nan outside mask [A/m^2]
    Jnx: FloatArray                # shape (ny, nx), np.nan outside mask [A/m^2]
    Jny: FloatArray                # shape (ny, nx), np.nan outside mask [A/m^2]
    Jn_mag: FloatArray             # shape (ny, nx), np.nan outside mask [A/m^2]
    dissipation: FloatArray        # shape (ny, nx), J·E [W/m^3], np.nan outside mask
    convergence: ConvergenceInfo
    meta: dict[str, object] = field(default_factory=dict)


@dataclass
class ScanResult:
    """2D raster scan output V(x_L, y_L) and ΔV(x_L, y_L)."""

    x_positions: FloatArray        # shape (nx_scan,)
    y_positions: FloatArray        # shape (ny_scan,)
    V_map: FloatArray              # shape (ny_scan, nx_scan) [V]
    V_dark: float                  # dark reference voltage [V]
    delta_V_map: FloatArray        # shape (ny_scan, nx_scan), V_map - V_dark [V]
    V_source_map: FloatArray       # shape (ny_scan, nx_scan) [V]
    I_total_map: FloatArray        # shape (ny_scan, nx_scan) [A]
    max_T_map: FloatArray          # shape (ny_scan, nx_scan) [K]
    converged_map: BoolArray       # shape (ny_scan, nx_scan)
    results_grid: list[list[SimulationResult]] | None = None


@dataclass
class IVCurveResult:
    """Current-voltage characteristic curve at fixed illumination state."""

    currents: FloatArray           # shape (N,) [A]
    voltages: FloatArray           # shape (N,) [V] (between V+ and V-)
    source_voltages: FloatArray    # shape (N,) [V]
    differential_resistance: FloatArray  # shape (N,), dV/dI [Ohm]
    converged: BoolArray           # shape (N,)
    x_L: float | None
    y_L: float | None
    T0: float


@dataclass
class LockInResult:
    """Quasi-static lock-in photoresponse at a single laser position (x_L, y_L)."""

    x_L: float
    y_L: float
    modulation: LockInModulation
    convention: LockInConvention
    harmonic: int
    V_dc: float
    V_lockin: float
    V_on: float
    V_dark: float
    phase_voltages: FloatArray | None = None


@dataclass
class LockInScanResult:
    """2D raster scan of quasi-static lock-in photoresponse."""

    x_positions: FloatArray
    y_positions: FloatArray
    V_lockin_map: FloatArray       # shape (ny_scan, nx_scan)
    V_dc_map: FloatArray           # shape (ny_scan, nx_scan)
    converged_map: BoolArray       # shape (ny_scan, nx_scan)
    modulation: LockInModulation
    convention: LockInConvention
    harmonic: int
```

---

### 6.2 `slm_sim/geometry.py`
```python
from __future__ import annotations

from dataclasses import dataclass, field, replace
import numpy as np
from .types import BoolArray, FloatArray, ProbeSpec, TapSide


@dataclass(frozen=True)
class SampleGeometry:
    """2D Cartesian masked thin-film geometry with terminals, voltage probes, and optional property maps.

    Grid convention:
        - Cell arrays (mask and optional *_map fields) have shape (ny, nx), axis 0 = y, axis 1 = x.
        - Node arrays (source_nodes, drain_nodes) have shape (ny + 1, nx + 1).
    """

    x_nodes: FloatArray
    y_nodes: FloatArray
    mask: BoolArray
    source_nodes: BoolArray
    drain_nodes: BoolArray
    probe_pos: ProbeSpec
    probe_neg: ProbeSpec
    aux_probes: dict[str, ProbeSpec] = field(default_factory=dict)
    Tc_map: FloatArray | None = None
    Jc0_map: FloatArray | None = None
    rho_n_map: FloatArray | None = None
    thickness_map: FloatArray | None = None

    def __post_init__(self) -> None:
        """Validate grid monotonicity, shapes, disjoint terminals, connectivity, probe containment, and maps."""
        ...

    @property
    def nx(self) -> int:
        """Number of grid columns along x."""
        ...

    @property
    def ny(self) -> int:
        """Number of grid rows along y."""
        ...

    @property
    def dx(self) -> float:
        """Uniform x cell width [m]."""
        ...

    @property
    def dy(self) -> float:
        """Uniform y cell height [m]."""
        ...

    @property
    def x_centers(self) -> FloatArray:
        """1D array of cell-center x coordinates, shape (nx,)."""
        ...

    @property
    def y_centers(self) -> FloatArray:
        """1D array of cell-center y coordinates, shape (ny,)."""
        ...

    @property
    def active_cell_count(self) -> int:
        """Total number of active cells (mask == True)."""
        ...

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Return (x_min, x_max, y_min, y_max) of full grid bounding box [m]."""
        ...

    @classmethod
    def four_wire_bridge(
        cls,
        L: float = 12.0e-6,
        W: float = 4.0e-6,
        L_v: float = 8.0e-6,
        tap_width: float = 1.0e-6,
        tap_length: float = 3.0e-6,
        tap_side: TapSide = "top",
        dx: float = 0.25e-6,
        dy: float = 0.25e-6,
        probe_kind: str = "segment",
    ) -> SampleGeometry:
        """Construct a centered 4-wire superconducting bridge with transversal voltage lines.

        Bridge spans x in [-L/2, +L/2], y in [-W/2, +W/2].
        Source I+ is at x = -L/2; Drain I- is at x = +L/2.
        Voltage taps of width tap_width and length tap_length sit centered at x = -L_v/2 (V+)
        and x = +L_v/2 (V-). Probes sit at the outer tips of the taps (point at tip center or
        segment across the full outer tip edge).
        Raises ValueError if tap_width + L_v >= L, L_v <= tap_width, or grid resolves taps < 2 cells.
        """
        ...

    @classmethod
    def rectangular_bridge(
        cls,
        L: float = 12.0e-6,
        W: float = 4.0e-6,
        L_v: float = 8.0e-6,
        dx: float = 0.25e-6,
        dy: float = 0.25e-6,
    ) -> SampleGeometry:
        """Construct a simple rectangular bridge (no taps) with internal point probes at (±L_v/2, 0)."""
        ...

    @classmethod
    def from_mask(
        cls,
        x_nodes: FloatArray,
        y_nodes: FloatArray,
        mask: BoolArray,
        source_nodes: BoolArray,
        drain_nodes: BoolArray,
        probe_pos: ProbeSpec,
        probe_neg: ProbeSpec,
        aux_probes: dict[str, ProbeSpec] | None = None,
    ) -> SampleGeometry:
        """Construct a custom SampleGeometry from arbitrary user-supplied grid and mask."""
        ...

    def element_centers(self) -> tuple[FloatArray, FloatArray]:
        """Return (xc_active, yc_active) 1D arrays of shape (N_e,) for active cells in row-major order."""
        ...

    def contains_point(self, x: float, y: float, tol: float = 1e-12) -> bool:
        """Return True if (x, y) falls inside or on the boundary of at least one active cell."""
        ...

    def with_defect(
        self,
        x_center: float,
        y_center: float,
        radius: float,
        Jc0_factor: float = 0.2,
        Tc_factor: float = 1.0,
        base_Jc0: float | None = None,
        base_Tc: float | None = None,
        shape: str = "circular",
    ) -> SampleGeometry:
        """Return a new SampleGeometry with a localized Jc0/Tc suppression defect inside mask.

        Note: If Jc0_map / Tc_map is not yet set on self, base_Jc0 / base_Tc must be provided
        so the returned map stores absolute SI values [A/m^2] and [K].
        """
        ...

    def with_inhomogeneity(
        self,
        Tc_map: FloatArray | None = None,
        Jc0_map: FloatArray | None = None,
        rho_n_map: FloatArray | None = None,
        thickness_map: FloatArray | None = None,
    ) -> SampleGeometry:
        """Return a copy of SampleGeometry with updated 2D spatial property maps."""
        ...
```

---

### 6.3 `slm_sim/thermal.py`
```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, runtime_checkable
import numpy as np
from .types import FloatArray


@runtime_checkable
class ThermalModel(Protocol):
    """Protocol for prescribed laser-induced temperature profiles T(x, y; x_L, y_L, T0)."""

    def delta_T(
        self,
        x: FloatArray,
        y: FloatArray,
        x_L: float,
        y_L: float,
    ) -> FloatArray:
        """Return temperature elevation ΔT(x, y) [K] above T0 for laser centered at (x_L, y_L)."""
        ...

    def __call__(
        self,
        x: FloatArray,
        y: FloatArray,
        x_L: float,
        y_L: float,
        T0: float,
    ) -> FloatArray:
        """Return absolute temperature T(x, y) = T0 + ΔT(x, y) [K]; validate T > 0."""
        ...


@dataclass(frozen=True)
class UniformTemperature:
    """Spatially uniform temperature elevation ΔT (independent of laser position)."""

    delta_T_val: float = 0.0

    def delta_T(self, x: FloatArray, y: FloatArray, x_L: float, y_L: float) -> FloatArray:
        """Return uniform array filled with delta_T_val matching shape of x."""
        ...

    def __call__(
        self, x: FloatArray, y: FloatArray, x_L: float, y_L: float, T0: float
    ) -> FloatArray:
        """Return T0 + delta_T_val everywhere; raise ValueError if T <= 0."""
        ...


@dataclass(frozen=True)
class LorentzianLaser:
    """Lorentzian laser-induced temperature elevation profile:
    ΔT(x, y) = delta_T_max / (1 + ((x - x_L)^2 + (y - y_L)^2) / radius^2).
    """

    delta_T_max: float
    radius: float  # HWHM r0 [m]

    def __post_init__(self) -> None:
        """Validate radius > 0 and finite delta_T_max."""
        ...

    @property
    def fwhm(self) -> float:
        """Return Full-Width at Half-Maximum 2 * radius [m]."""
        ...

    def with_amplitude(self, delta_T_max: float) -> LorentzianLaser:
        """Return copy with updated peak temperature rise delta_T_max [K]."""
        ...

    def delta_T(self, x: FloatArray, y: FloatArray, x_L: float, y_L: float) -> FloatArray:
        """Evaluate Lorentzian ΔT(x, y) [K] on arrays x, y."""
        ...

    def __call__(
        self, x: FloatArray, y: FloatArray, x_L: float, y_L: float, T0: float
    ) -> FloatArray:
        """Return T0 + delta_T(x, y, x_L, y_L) [K]; raise ValueError if any T <= 0."""
        ...


@dataclass(frozen=True)
class GaussianLaser:
    """Gaussian laser-induced temperature elevation profile:
    ΔT(x, y) = delta_T_max * exp(-((x - x_L)^2 + (y - y_L)^2) / (2 * sigma^2)).
    """

    delta_T_max: float
    sigma: float  # standard deviation [m]

    def __post_init__(self) -> None:
        """Validate sigma > 0 and finite delta_T_max."""
        ...

    @classmethod
    def from_hwhm(cls, delta_T_max: float, hwhm: float) -> GaussianLaser:
        """Construct GaussianLaser from Half-Width at Half-Maximum [m]."""
        ...

    @classmethod
    def from_fwhm(cls, delta_T_max: float, fwhm: float) -> GaussianLaser:
        """Construct GaussianLaser from Full-Width at Half-Maximum [m]."""
        ...

    def with_amplitude(self, delta_T_max: float) -> GaussianLaser:
        """Return copy with updated peak temperature rise delta_T_max [K]."""
        ...

    def delta_T(self, x: FloatArray, y: FloatArray, x_L: float, y_L: float) -> FloatArray:
        """Evaluate Gaussian ΔT(x, y) [K] on arrays x, y."""
        ...

    def __call__(
        self, x: FloatArray, y: FloatArray, x_L: float, y_L: float, T0: float
    ) -> FloatArray:
        """Return T0 + delta_T(x, y, x_L, y_L) [K]; raise ValueError if any T <= 0."""
        ...


@dataclass(frozen=True)
class CallableThermalModel:
    """Adapter wrapping an arbitrary user function fn(x, y, x_L, y_L) -> ΔT [K]."""

    fn: Callable[[FloatArray, FloatArray, float, float], FloatArray]

    def delta_T(self, x: FloatArray, y: FloatArray, x_L: float, y_L: float) -> FloatArray:
        """Invoke user callable and validate shape & finiteness."""
        ...

    def __call__(
        self, x: FloatArray, y: FloatArray, x_L: float, y_L: float, T0: float
    ) -> FloatArray:
        """Return T0 + delta_T(x, y, x_L, y_L) [K]; raise ValueError if any T <= 0."""
        ...
```

---

### 6.4 `slm_sim/constitutive.py`
```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable
import numpy as np
from .types import FloatArray, MaterialParameters


@dataclass(frozen=True)
class ConstitutiveEvaluation:
    """Vectorized evaluation of local constitutive response over an arbitrary array shape."""

    W: FloatArray        # Convex power/energy-rate density [W/m^3]
    Jx: FloatArray       # Total current density x [A/m^2]
    Jy: FloatArray       # Total current density y [A/m^2]
    Jsx: FloatArray      # Supercurrent density x [A/m^2]
    Jsy: FloatArray      # Supercurrent density y [A/m^2]
    Jnx: FloatArray      # Normal current density x [A/m^2]
    Jny: FloatArray      # Normal current density y [A/m^2]
    Dxx: FloatArray      # Tangent ∂Jx/∂Ex [S/m]
    Dxy: FloatArray      # Tangent ∂Jx/∂Ey == ∂Jy/∂Ex [S/m]
    Dyy: FloatArray      # Tangent ∂Jy/∂Ey [S/m]


@runtime_checkable
class ConstitutiveModel(Protocol):
    """Protocol for 2D local superconducting + normal constitutive transport laws."""

    material: MaterialParameters

    def critical_current_density(
        self,
        T: FloatArray,
        Tc: FloatArray | float | None = None,
        Jc0: FloatArray | float | None = None,
    ) -> FloatArray:
        """Compute J_c(T) [A/m^2] (0 for T >= Tc)."""
        ...

    def normal_conductivity(
        self,
        T: FloatArray,
        rho_n: FloatArray | float | None = None,
    ) -> FloatArray:
        """Compute normal-channel conductivity σ_n(T) [S/m]."""
        ...

    def evaluate(
        self,
        Ex: FloatArray,
        Ey: FloatArray,
        T: FloatArray,
        Tc: FloatArray | float | None = None,
        Jc0: FloatArray | float | None = None,
        rho_n: FloatArray | float | None = None,
        e0_override: float | None = None,
    ) -> ConstitutiveEvaluation:
        """Evaluate W, J, J_s, J_n, and exact 2x2 SPD tangent D = ∂J/∂E elementwise."""
        ...

    def effective_e0(self) -> float | None:
        """Return model regularization field E0 [V/m], or None if purely linear."""
        ...


@dataclass(frozen=True)
class SmoothTwoFluidModel:
    """Regularized Nonlinear DC Two-Fluid Model (Default):
    J = σ_n(T) * E + J_c(T) * E / sqrt(|E|^2 + E_0^2).
    """

    material: MaterialParameters
    e0: float | None = None
    e0_ratio: float = 1e-3

    def __post_init__(self) -> None:
        """Validate e0 > 0 (if provided) and e0_ratio > 0."""
        ...

    def effective_e0(self) -> float:
        """Return e0 if given, else e0_ratio * material.characteristic_field [V/m]."""
        ...

    def critical_current_density(
        self,
        T: FloatArray,
        Tc: FloatArray | float | None = None,
        Jc0: FloatArray | float | None = None,
    ) -> FloatArray:
        """Compute J_c(T) using material.jc_scaling ('gl', 'bardeen', or 'linear')."""
        ...

    def normal_conductivity(
        self,
        T: FloatArray,
        rho_n: FloatArray | float | None = None,
    ) -> FloatArray:
        """Compute σ_n(T) = 1 / rho_n (or 1 / material.rho_n_fn(T) if provided)."""
        ...

    def evaluate(
        self,
        Ex: FloatArray,
        Ey: FloatArray,
        T: FloatArray,
        Tc: FloatArray | float | None = None,
        Jc0: FloatArray | float | None = None,
        rho_n: FloatArray | float | None = None,
        e0_override: float | None = None,
    ) -> ConstitutiveEvaluation:
        """Vectorized evaluation of SmoothTwoFluidModel W, J_s, J_n, J, and exact SPD D."""
        ...


@dataclass(frozen=True)
class PowerLawTwoFluidModel:
    """Power-law flux-creep + normal shunt two-fluid model:
    J = σ_n(T) * E + J_c(T) * E_c^(-1/n) * (|E|^2 + E_0^2)^((1/n - 1)/2) * E.
    """

    material: MaterialParameters
    n: float = 10.0
    ec: float = 1e-4
    e0: float | None = None
    e0_ratio: float = 1e-3

    def __post_init__(self) -> None:
        """Validate n >= 1.0, ec > 0, e0 > 0 / e0_ratio > 0."""
        ...

    def effective_e0(self) -> float:
        """Return e0 if given, else e0_ratio * ec [V/m]."""
        ...

    def critical_current_density(
        self,
        T: FloatArray,
        Tc: FloatArray | float | None = None,
        Jc0: FloatArray | float | None = None,
    ) -> FloatArray:
        """Compute J_c(T) [A/m^2]."""
        ...

    def normal_conductivity(
        self,
        T: FloatArray,
        rho_n: FloatArray | float | None = None,
    ) -> FloatArray:
        """Compute σ_n(T) [S/m]."""
        ...

    def evaluate(
        self,
        Ex: FloatArray,
        Ey: FloatArray,
        T: FloatArray,
        Tc: FloatArray | float | None = None,
        Jc0: FloatArray | float | None = None,
        rho_n: FloatArray | float | None = None,
        e0_override: float | None = None,
    ) -> ConstitutiveEvaluation:
        """Vectorized evaluation of PowerLawTwoFluidModel W, J_s, J_n, J, and exact SPD D."""
        ...


@dataclass(frozen=True)
class LinearBolometricModel:
    """Purely linear ohmic resistive-transition benchmark model (J_s == 0)."""

    material: MaterialParameters
    transition_width: float = 0.2
    floor_ratio: float = 1e-6

    def __post_init__(self) -> None:
        """Validate transition_width > 0 and 0 < floor_ratio < 1."""
        ...

    def effective_e0(self) -> None:
        """Return None (linear constitutive law requires no E0 regularization)."""
        ...

    def critical_current_density(
        self,
        T: FloatArray,
        Tc: FloatArray | float | None = None,
        Jc0: FloatArray | float | None = None,
    ) -> FloatArray:
        """Return zeros of same shape as T (no supercurrent channel in linear bolometric limit)."""
        ...

    def normal_conductivity(
        self,
        T: FloatArray,
        rho_n: FloatArray | float | None = None,
    ) -> FloatArray:
        """Return smooth 1 / ρ(T) across the tanh resistive transition around Tc."""
        ...

    def evaluate(
        self,
        Ex: FloatArray,
        Ey: FloatArray,
        T: FloatArray,
        Tc: FloatArray | float | None = None,
        Jc0: FloatArray | float | None = None,
        rho_n: FloatArray | float | None = None,
        e0_override: float | None = None,
    ) -> ConstitutiveEvaluation:
        """Evaluate linear ohmic response with J_s = 0, J = J_n = σ(T)E, D = σ(T) I_2."""
        ...


def nbn_preset() -> MaterialParameters:
    """Default NbN thin-film parameters: Tc=10 K, rho_n=1e-6 Ohm*m, Jc0=1e10 A/m^2, d=50 nm."""
    ...


def nb_preset() -> MaterialParameters:
    """Nb thin-film parameters: Tc=9 K, rho_n=1e-7 Ohm*m, Jc0=5e10 A/m^2, d=50 nm."""
    ...


def ybco_preset() -> MaterialParameters:
    """YBCO thin-film parameters: Tc=90 K, rho_n=1e-6 Ohm*m, Jc0=3e10 A/m^2, d=100 nm."""
    ...
```

---

### 6.5 `slm_sim/solver.py`
```python
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
import scipy.sparse as sp
from .constitutive import ConstitutiveModel
from .geometry import SampleGeometry
from .thermal import ThermalModel
from .types import BiasMode, BoolArray, ConvergenceInfo, FloatArray, ProbeSpec, SimulationResult, SolverConfig


@dataclass(frozen=True)
class FEMMeshData:
    """Precomputed Q1 bilinear finite-element topology, quadrature data, and prolongation operators."""

    n_active_cells: int
    n_active_nodes: int
    active_cell_iy: NDArray[np.intp]      # shape (N_e,)
    active_cell_ix: NDArray[np.intp]      # shape (N_e,)
    node_to_active: NDArray[np.intp]      # shape (ny + 1, nx + 1), -1 for inactive
    active_node_iy: NDArray[np.intp]      # shape (N_act,)
    active_node_ix: NDArray[np.intp]      # shape (N_act,)
    elem_nodes: NDArray[np.intp]          # shape (N_e, 4), CCW local node active indices
    coo_rows: NDArray[np.intp]            # shape (16 * N_e,)
    coo_cols: NDArray[np.intp]            # shape (16 * N_e,)
    gauss_x: FloatArray                   # shape (N_e, 4) [m]
    gauss_y: FloatArray                   # shape (N_e, 4) [m]
    gauss_weight: float                   # dx * dy / 4 [m^2]
    Gx: FloatArray                        # shape (4, 4), dN_a/dx at Gauss points [1/m]
    Gy: FloatArray                        # shape (4, 4), dN_a/dy at Gauss points [1/m]
    Gx_center: FloatArray                 # shape (4,), dN_a/dx at cell center (0, 0) [1/m]
    Gy_center: FloatArray                 # shape (4,), dN_a/dy at cell center (0, 0) [1/m]
    elem_thickness: FloatArray            # shape (N_e,) [m]
    elem_Tc: FloatArray | None            # shape (N_e,) [K] or None
    elem_Jc0: FloatArray | None           # shape (N_e,) [A/m^2] or None
    elem_rho_n: FloatArray | None         # shape (N_e,) [Ohm*m] or None
    source_active_mask: BoolArray         # shape (N_act,)
    drain_active_mask: BoolArray          # shape (N_act,)
    source_flux_weights: FloatArray       # shape (N_act,), normalized boundary integral weights summing to 1


class TransportSolver:
    """2D Q1-FEM nonlinear solver for ∇·(d J(-∇φ, T)) = 0 with damped Newton & continuation."""

    def __init__(
        self,
        geometry: SampleGeometry,
        constitutive: ConstitutiveModel,
        config: SolverConfig | None = None,
    ) -> None:
        """Build precomputed Q1-FEM mesh data and DOF reduction operators."""
        ...

    @property
    def geometry(self) -> SampleGeometry:
        """Return associated SampleGeometry."""
        ...

    @property
    def constitutive(self) -> ConstitutiveModel:
        """Return associated ConstitutiveModel."""
        ...

    @property
    def config(self) -> SolverConfig:
        """Return SolverConfig."""
        ...

    @property
    def mesh(self) -> FEMMeshData:
        """Return precomputed FEMMeshData."""
        ...

    def evaluate_temperature_at_gauss(
        self,
        thermal: ThermalModel,
        x_L: float,
        y_L: float,
        T0: float,
    ) -> FloatArray:
        """Evaluate T(x, y) [K] at all (N_e, 4) Gauss quadrature points."""
        ...

    def evaluate_functional(
        self,
        phi_active: FloatArray,
        T_gauss: FloatArray,
        bias_value: float,
        bias_mode: BiasMode,
        e0_override: float | None = None,
    ) -> float:
        """Evaluate total convex energy functional F[phi] for given nodal potentials and T_gauss."""
        ...

    def solve(
        self,
        T_gauss: FloatArray,
        bias_value: float,
        T_centers: FloatArray | None = None,
        bias_mode: BiasMode | None = None,
        initial_phi: FloatArray | None = None,
        x_L: float | None = None,
        y_L: float | None = None,
        T0: float = 0.0,
    ) -> SimulationResult:
        """Solve nonlinear transport problem for given Gauss-point temperature array T_gauss [K].

        Raises RuntimeError only if solver configuration forbids fallback and Newton diverges;
        otherwise always attaches ConvergenceInfo (check result.convergence.converged).
        """
        ...

    def solve_for_laser(
        self,
        thermal: ThermalModel,
        x_L: float,
        y_L: float,
        T0: float,
        bias_value: float,
        bias_mode: BiasMode | None = None,
        initial_phi: FloatArray | None = None,
    ) -> SimulationResult:
        """Evaluate thermal(x_L, y_L, T0) at Gauss points and cell centers, then call solve()."""
        ...

    def probe_potential(self, phi_grid: FloatArray, probe: ProbeSpec) -> float:
        """Extract exact Q1-interpolated scalar potential [V] for a point or segment ProbeSpec."""
        ...
```

---

### 6.6 `slm_sim/measurement.py`
```python
from __future__ import annotations

import numpy as np
from .geometry import SampleGeometry
from .types import FloatArray, ProbeSpec, SimulationResult


def measure_probe_potential(
    geometry: SampleGeometry,
    phi_grid: FloatArray,
    probe: ProbeSpec,
) -> float:
    """Measure Q1-interpolated potential [V] at a point or length-averaged segment ProbeSpec."""
    ...


def measure_voltage(
    geometry: SampleGeometry,
    phi_grid: FloatArray,
    probe_pos: ProbeSpec | None = None,
    probe_neg: ProbeSpec | None = None,
) -> float:
    """Return V = phi(probe_pos) - phi(probe_neg) [V], defaulting to geometry's primary V+/V- probes."""
    ...


def measure_voltage_between_points(
    geometry: SampleGeometry,
    result_or_phi: SimulationResult | FloatArray,
    p_pos: tuple[float, float],
    p_neg: tuple[float, float],
) -> float:
    """Convenience wrapper measuring V = phi(x1, y1) - phi(x2, y2) [V] between two (x, y) coordinates."""
    ...


def compute_cross_section_current(
    geometry: SampleGeometry,
    result: SimulationResult,
    x_coord: float,
    thickness: float | None = None,
) -> float:
    """Integrate sheet current I(x) = ∫ Jx(x, y) * d(x, y) dy [A] across active cells at nearest column to x_coord.

    Thickness resolution order: explicit `thickness` arg -> `geometry.thickness_map` -> `result.meta["thickness"]`
    (which `TransportSolver.solve()` always populates from `constitutive.material.thickness`).
    """
    ...


def compute_normal_fraction(result: SimulationResult) -> FloatArray:
    """Compute local normal current fraction |J_n| / (|J_n| + |J_s|), shape (ny, nx), NaN where |J|==0 or outside mask."""
    ...


def compute_power_dissipation(
    geometry: SampleGeometry,
    result: SimulationResult,
    thickness: float | None = None,
) -> float:
    """Compute total Joule power dissipation P = ∫ d * (J · E) dA [W] over active cells.

    Thickness resolution order: explicit `thickness` arg -> `geometry.thickness_map` -> `result.meta["thickness"]`.
    """
    ...


def verify_current_conservation(
    geometry: SampleGeometry,
    result: SimulationResult,
    x_positions: FloatArray | None = None,
    thickness: float | None = None,
) -> tuple[FloatArray, float]:
    """Evaluate cross-sectional current I(x) at selected x columns and max relative error |I(x) - I_total| / |I_total|."""
    ...
```

---

### 6.7 `slm_sim/scanner.py`
```python
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .constitutive import ConstitutiveModel
from .geometry import SampleGeometry
from .solver import TransportSolver
from .thermal import ThermalModel
from .types import (
    BiasMode,
    FloatArray,
    IVCurveResult,
    LockInConvention,
    LockInModulation,
    LockInResult,
    LockInScanResult,
    SimulationResult,
    ScanResult,
    SolverConfig,
)


class SLMSimulator:
    """High-level coordinator connecting SampleGeometry, ThermalModel, ConstitutiveModel, and TransportSolver."""

    def __init__(
        self,
        geometry: SampleGeometry,
        thermal: ThermalModel,
        constitutive: ConstitutiveModel,
        T0: float,
        I_bias: float,
        solver_config: SolverConfig | None = None,
    ) -> None:
        """Initialize simulator with default bath temperature T0 [K] and bias value I_bias [A] (or V in voltage mode)."""
        ...

    @property
    def geometry(self) -> SampleGeometry:
        """Return SampleGeometry."""
        ...

    @property
    def thermal(self) -> ThermalModel:
        """Return default ThermalModel."""
        ...

    @property
    def constitutive(self) -> ConstitutiveModel:
        """Return ConstitutiveModel."""
        ...

    @property
    def solver(self) -> TransportSolver:
        """Return underlying TransportSolver."""
        ...

    def evaluate(
        self,
        x_L: float,
        y_L: float,
        *,
        T0: float | None = None,
        I_bias: float | None = None,
        thermal: ThermalModel | None = None,
        bias_mode: BiasMode | None = None,
        initial_phi: FloatArray | None = None,
    ) -> SimulationResult:
        """Core single-spot function: given laser center (x_L, y_L) [m], compute T, J_s, J_n, J, E, phi, and V."""
        ...

    def dark_state(
        self,
        *,
        T0: float | None = None,
        I_bias: float | None = None,
        bias_mode: BiasMode | None = None,
    ) -> SimulationResult:
        """Solve unilluminated state (ΔT = 0 everywhere at T = T0)."""
        ...

    def photoresponse(
        self,
        x_L: float,
        y_L: float,
        *,
        T0: float | None = None,
        I_bias: float | None = None,
        thermal: ThermalModel | None = None,
    ) -> tuple[float, SimulationResult, SimulationResult]:
        """Return (ΔV = V_on - V_dark, on_result, dark_result) at (x_L, y_L)."""
        ...

    def scan(
        self,
        x_positions: FloatArray,
        y_positions: FloatArray,
        *,
        T0: float | None = None,
        I_bias: float | None = None,
        thermal: ThermalModel | None = None,
        warm_start: bool = True,
        store_full_results: bool = False,
        n_jobs: int = 1,
    ) -> ScanResult:
        """Run a 2D SLM raster scan over (x_positions, y_positions) [m].

        When n_jobs == 1 and warm_start == True, traverses in serpentine order passing prior phi.
        When n_jobs != 1 (uses joblib), runs independent scan lines in parallel with per-line warm start.
        """
        ...

    def line_scan(
        self,
        x_positions: FloatArray,
        y_positions: FloatArray,
        *,
        T0: float | None = None,
        I_bias: float | None = None,
        thermal: ThermalModel | None = None,
        warm_start: bool = True,
    ) -> tuple[FloatArray, list[SimulationResult]]:
        """Evaluate along a 1D path defined by equal-length arrays (x_positions, y_positions); return (V_array, results)."""
        ...

    def iv_curve(
        self,
        currents: FloatArray,
        *,
        x_L: float | None = None,
        y_L: float | None = None,
        T0: float | None = None,
        thermal: ThermalModel | None = None,
        illuminated: bool = False,
        warm_start: bool = True,
    ) -> IVCurveResult:
        """Sweep bias currents in ascending order (with optional laser at x_L, y_L when illuminated=True)."""
        ...

    def lockin_response(
        self,
        x_L: float,
        y_L: float,
        *,
        modulation: LockInModulation = "chopped",
        convention: LockInConvention = "fundamental_rms",
        harmonic: int = 1,
        delta_T_dc: float | None = None,
        delta_T_ac: float | None = None,
        n_phase_samples: int = 16,
        T0: float | None = None,
        I_bias: float | None = None,
        V_dark_cache: float | None = None,
    ) -> LockInResult:
        """Compute quasi-static kHz lock-in voltage response at (x_L, y_L)."""
        ...

    def lockin_scan(
        self,
        x_positions: FloatArray,
        y_positions: FloatArray,
        *,
        modulation: LockInModulation = "chopped",
        convention: LockInConvention = "fundamental_rms",
        harmonic: int = 1,
        delta_T_dc: float | None = None,
        delta_T_ac: float | None = None,
        n_phase_samples: int = 16,
        T0: float | None = None,
        I_bias: float | None = None,
    ) -> LockInScanResult:
        """Run a 2D SLM raster scan returning lock-in harmonic voltage map V_lockin(x_L, y_L)."""
        ...
```

---

### 6.8 `slm_sim/plotting.py`
```python
from __future__ import annotations

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from .geometry import SampleGeometry
from .types import IVCurveResult, LockInScanResult, ScanResult, SimulationResult


def plot_geometry(
    geometry: SampleGeometry,
    ax: Axes | None = None,
    show_probes: bool = True,
    show_terminals: bool = True,
) -> tuple[Figure, Axes]:
    """Plot 2D bridge geometry mask, I+/I- terminals, and V+/V- probe lines in micrometers."""
    ...


def plot_temperature(
    geometry: SampleGeometry,
    result: SimulationResult,
    ax: Axes | None = None,
    cmap: str = "inferno",
) -> tuple[Figure, Axes]:
    """Plot 2D temperature map T(x, y) [K] with sample outline and laser center marker."""
    ...


def plot_currents(
    geometry: SampleGeometry,
    result: SimulationResult,
    component: str = "total",  # "total" | "super" | "normal" | "normal_fraction"
    ax: Axes | None = None,
    show_streamlines: bool = True,
    quiver_stride: int = 2,
) -> tuple[Figure, Axes]:
    """Plot 2D magnitude heatmap and vector/streamline overlay of J, J_s, J_n, or |J_n|/|J|."""
    ...


def plot_potential(
    geometry: SampleGeometry,
    result: SimulationResult,
    ax: Axes | None = None,
    n_contours: int = 15,
) -> tuple[Figure, Axes]:
    """Plot electrostatic potential φ(x, y) [mV or uV] with equipotential contours."""
    ...


def plot_slm_map(
    scan_result: ScanResult | LockInScanResult,
    geometry: SampleGeometry | None = None,
    quantity: str = "delta_V",  # "delta_V" | "V" | "lockin"
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot 2D SLM raster response V(x_L, y_L) or ΔV(x_L, y_L), optionally overlaid with bridge outline."""
    ...


def plot_iv_curve(
    iv_results: IVCurveResult | dict[str, IVCurveResult],
    ax: Axes | None = None,
    current_unit: str = "uA",
    voltage_unit: str = "mV",
) -> tuple[Figure, Axes]:
    """Plot one or more I-V curves (e.g. dark vs. illuminated)."""
    ...


def plot_summary(
    geometry: SampleGeometry,
    result: SimulationResult,
) -> Figure:
    """Create a 2x2 diagnostic figure showing T(x,y), φ(x,y), J_s(x,y), and J_n(x,y)."""
    ...
```

---

### 6.9 `slm_sim/__init__.py`
Must explicitly re-export (`__all__`) the complete public API:
- Types & configs: `BiasMode`, `TapSide`, `JcScaling`, `LockInModulation`, `LockInConvention`, `ProbeSpec`, `MaterialParameters`, `SolverConfig`, `ConvergenceInfo`, `SimulationResult`, `ScanResult`, `IVCurveResult`, `LockInResult`, `LockInScanResult`
- Geometry: `SampleGeometry`
- Thermal: `ThermalModel`, `UniformTemperature`, `LorentzianLaser`, `GaussianLaser`, `CallableThermalModel`
- Constitutive & presets: `ConstitutiveEvaluation`, `ConstitutiveModel`, `SmoothTwoFluidModel`, `PowerLawTwoFluidModel`, `LinearBolometricModel`, `nbn_preset`, `nb_preset`, `ybco_preset`
- Solver & measurement: `TransportSolver`, `measure_voltage`, `measure_voltage_between_points`, `compute_cross_section_current`, `compute_normal_fraction`, `compute_power_dissipation`, `verify_current_conservation`
- Scanner & plotting: `SLMSimulator`, `plot_geometry`, `plot_temperature`, `plot_currents`, `plot_potential`, `plot_slm_map`, `plot_iv_curve`, `plot_summary`

---

## 7. Sub-Objectives & Recommended Implementation Order

Execute implementation strictly in the following 8 incremental milestones, validating each before proceeding:

1. **Milestone 1 — Package Scaffold & Core Types (`pyproject.toml`, `types.py`):**
   Set up `src`-layout package, configure `pytest`, implement all validated dataclasses/aliases in `types.py`.
   *Exit check:* `pip install -e ".[dev]"` (or `pytest` discovery) imports `slm_sim.types` cleanly.

2. **Milestone 2 — 4-Wire Bridge Geometry & Spatial Maps (`geometry.py`, `tests/test_geometry.py`):**
   Implement `SampleGeometry`, `four_wire_bridge`, `rectangular_bridge`, `from_mask`, topological connectivity validation, `with_defect`, and `with_inhomogeneity`.
   *Exit check:* All geometry & validation unit tests pass.

3. **Milestone 3 — Thermal Profiles (`thermal.py`, `tests/test_thermal.py`):**
   Implement `UniformTemperature`, `LorentzianLaser`, `GaussianLaser`, `CallableThermalModel` and non-positive temperature error checks.
   *Exit check:* Exact analytical values, HWHM/FWHM checks, and array shape preservation pass.

4. **Milestone 4 — Constitutive Laws & Presets (`constitutive.py`, `tests/test_constitutive.py`):**
   Implement `SmoothTwoFluidModel`, `PowerLawTwoFluidModel`, `LinearBolometricModel`, and presets `nbn_preset`, `nb_preset`, `ybco_preset`.
   *Exit check:* Central finite-difference verification of $\nabla_{\mathbf{E}} W = \mathbf{J}$ and $\partial\mathbf{J}/\partial\mathbf{E} = \mathbf{D}$ passes to $< 10^{-6}$ relative error across zero, subcritical, crossover, and $T \ge T_c$ points.

5. **Milestone 5 — Q1-FEM Transport Solver (`solver.py`, `measurement.py`):**
   Implement `FEMMeshData`, vectorized assembly, `BiasMode` prolongation operators, damped Newton with Armijo line search, Levenberg–Marquardt safeguard, $E_0$ homotopy continuation, field reconstruction, and probe/flux diagnostics.
   *Exit check:* Exact 1D benchmark, Ohm's law $T \ge T_c$ limit, and Kirchhoff terminal current conservation pass.

6. **Milestone 6 — High-Level `SLMSimulator` & Lock-In (`scanner.py`, `__init__.py`):**
   Implement `evaluate`, `dark_state`, `photoresponse`, `scan` (serpentine warm-start + optional `joblib`), `line_scan`, `iv_curve`, `lockin_response`, and `lockin_scan`.
   *Exit check:* Warm-start vs cold-start equivalence, IV sweep continuity, and lock-in tests pass in `tests/test_scanner.py`.

7. **Milestone 7 — Visualization & Examples (`plotting.py`, `examples/`, `tests/test_plotting.py`):**
   Implement all plotting helpers (`Agg`-safe, scaled in $\mu\text{m}$ for coordinates) and two runnable demo scripts (`single_spot_demo.py`, `slm_raster_scan_demo.py`).
   *Exit check:* All plotting tests produce figures without errors or warnings, and both example scripts run cleanly headless.

8. **Milestone 8 — Full Physics Verification Suite (`tests/test_solver_physics.py`):**
   Implement and verify every quantitative benchmark in Section 9.
   *Exit check:* Full `pytest -v` run passes with 0 failures.

---

## 8. Strict Coding Rules & Pitfalls for the Coding Agent

1. **SI Units Only Internally:** All computations, stored arrays, and method arguments use SI units (`m`, `K`, `A`, `V`, `A/m^2`, `V/m`, `Ohm*m`). Unit conversions ($\mu\text{m}$, $\mu\text{A}$, $\text{mV}$) occur **only** in `plotting.py` labels/axes and optional user printouts.
2. **Array Indexing Consistency:** Always store cell maps as `(ny, nx)` (`iy` first, `ix` second) and nodal maps as `(ny + 1, nx + 1)`. Never transpose `(x, y)` silently without explicit comment; always match `np.meshgrid(x, y, indexing="xy")`.
3. **NaN Masking Outside Active Domain:** Set all inactive cells (`~mask`) to `np.nan` in `T`, `E*`, `J*`, and `dissipation`, and inactive nodes to `np.nan` in `phi`. Never return arbitrary `0.0` outside `mask` where values are unphysical.
4. **Vectorized Assembly Only:** Never write Python `for` loops over active elements `0..N_e-1` inside `solver.py`, `thermal.py`, or `constitutive.py`. Use vectorized NumPy broadcasting and `scipy.sparse.coo_matrix` / `tocsr()` with precomputed `coo_rows` / `coo_cols`.
5. **Preserve Physical Edge Cases:** Handle cleanly without errors or NaNs:
   - `I_bias == 0.0` (trivial zero solution in 0 iterations),
   - `I_bias < 0.0` (negative bias must satisfy exact odd symmetry $V(-I) = -V(I)$),
   - `delta_T_max == 0.0` (exact dark state),
   - Laser center `(x_L, y_L)` far outside the bridge bounding box (tail heating only).
6. **Zero Silent Clamping / Explicit Failures:** Never silently clip negative temperatures ($T \le 0$), invalid geometries, disconnected graphs, out-of-domain probes, or invalid parameters—raise `ValueError` with a clear message stating which constraint failed and the observed vs. expected values.
7. **Scale-Invariant Tolerances:** Never hardcode fixed residual thresholds in Amps without normalizing by `I_scale` (since Nb vs. YBCO or nanoscale vs. wide bridges span orders of magnitude in $I_c$).
8. **Picklable & Deterministic State:** Avoid lambdas or unpicklable closures inside `SLMSimulator` or `SolverConfig` so `joblib` (`n_jobs > 1`) works on Windows (`spawn` multiprocessing) without serialization errors. Keep all algorithms 100% deterministic (no unseeded RNG).
9. **Strict Separation of Concerns:** `thermal.py` knows nothing about currents/FEM; `constitutive.py` knows nothing about meshes/geometry; `solver.py` does not hardcode Lorentzian lasers; `plotting.py` performs no physics solves.
10. **Headless Plot Compatibility:** Never call `plt.show()` inside `slm_sim` library functions (`plotting.py` returns `(fig, ax)` or `fig`). Tests must use `matplotlib.use("Agg")` and `plt.close(fig)`.

---

## 9. Verification, Testing & Acceptance Criteria

The coding agent must implement automated tests covering **every** benchmark below and run `pytest -v` after the final edit with all tests passing:

| # | Test File | Verification Requirement & Quantitative Pass Criterion |
|---|---|---|
| 1 | `test_geometry.py` | **Geometry & Validation:** Correct active cell count and dimensions for `"top"`, `"bottom"`, `"both"` 4-wire bridges; rejection of disconnected masks, overlapping source/drain nodes, sub-2-cell taps, and out-of-domain probes (`pytest.raises(ValueError)`). `with_defect` modifies only intended region. |
| 2 | `test_thermal.py` | **Thermal Profiles:** `LorentzianLaser` peak $\Delta T(x_L, y_L) = \Delta T_{\max}$ and exact half-maximum $\Delta T_{\max}/2$ at distance $r_0$; `GaussianLaser.from_hwhm` exact half-maximum at `hwhm`; `CallableThermalModel` shape and `T <= 0` error handling. |
| 3 | `test_constitutive.py` | **Exact Derivative Verification:** Central finite-difference check ($\delta E = 10^{-7}\max(|E|, E_0)$) verifying $\nabla_{\mathbf{E}} W = \mathbf{J}$ and $\partial\mathbf{J}/\partial\mathbf{E} = \mathbf{D}$ to **`< 1e-6` relative error** for `SmoothTwoFluidModel`, `PowerLawTwoFluidModel`, and `LinearBolometricModel` across $E=0$, subcritical, crossover, and $T > T_c$ regimes; verify $\mathbf{D}$ eigenvalues strictly $> 0$ everywhere. |
| 4 | `test_solver_physics.py` | **Exact 1D Uniform Bridge Benchmark:** On `rectangular_bridge` with `UniformTemperature`: (a) compare 2D FEM voltage $V$ and $(\mathbf{J}_s, \mathbf{J}_n)$ against the exact scalar 1D equation $I/(Wd) = \sigma_n E + J_c E/\sqrt{E^2 + E_0^2}$ across subcritical and overcritical $I$ to **`< 1e-10` relative error**; (b) compare against ideal sharp-limit ($E_0 \to 0$) $V = \frac{L_v}{Wd\sigma_n}\max(0, I - I_c(T))$ at $I = 2 I_c$ with small $E_0$ to **`< 1e-3` relative error**. |
| 5 | `test_solver_physics.py` | **Normal-State Ohm's Law Limit ($T \ge T_c$):** On uniform $T = 1.2\,T_c$, verify $|\mathbf{J}_s| == 0$ everywhere (`< 1e-15`), `SmoothTwoFluidModel` matches `LinearBolometricModel`, and rectangular bridge satisfies $V = I \rho_N L_v / (Wd)$ to **`< 1e-10` relative error**. |
| 6 | `test_solver_physics.py` | **4-Wire Bridge Realism & Voltage-Line Verification:** On default `four_wire_bridge`: (a) current entering each transversal voltage arm across $y = \pm W/2$ is negligible (**`< 1e-3 * I_bias`**); (b) potential variation across each outer tap tip width is flat (**`std(phi_tip) < 1e-4 * |V_probes|` + `1e-12`**); (c) narrow-tap limit ($w_v \to 0.4\,\mu\text{m}$) converges toward ideal rectangular bridge voltage within **`< 5%`** (remaining difference is physical T-junction shunting); (d) spatial selectivity: hotspot at $x_L = \pm 5.2\,\mu\text{m}$ (outside $[-L_v/2, +L_v/2]$) gives **$> 10\times$ smaller** $\Delta V$ than same hotspot at $x_L = 0$. |
| 7 | `test_solver_physics.py` | **Kirchhoff Current Conservation:** With an intense off-center hotspot driving asymmetric current diversion ($x_L = 0, y_L = +1.0\,\mu\text{m}$), verify FEM terminal flux error $< 10^{-9}|I_{\text{bias}}|$ and cross-sectional integral `compute_cross_section_current` equals $I_{\text{bias}}$ to **`< 2%`** at every interior bridge $x$ away from T-junction cell faces (and `< 3%` everywhere). |
| 8 | `test_solver_physics.py` | **Symmetry & Invariance:** On symmetric bridge (`tap_side="both"` or centered hotspot): (a) odd bias $V(-I) = -V(I)$ to **`< 1e-10`**; (b) mirror across $x=0$ (`x_L` $\to$ `-x_L`) yields identical $V$ to **`< 1e-8`**; (c) mirror across $y=0$ (`y_L` $\to$ `-y_L` on symmetric mask) yields identical $V$ to **`< 1e-8`** and mirrored $J_y \to -J_y$. |
| 9 | `test_solver_physics.py` | **Hotspot Current Rerouting & $I_c$ Threshold:** With localized hotspot heating half the bridge above $T_c$ at $I_{\text{bias}} < 0.4\,I_{c,\text{dark}}$, verify current visibly diverts around the hot core ($|\mathbf{J}(x_L, y_L)| < |\mathbf{J}(x_L, -W/4)|$) while $V$ remains near the subcritical baseline, then rises sharply once $I_{\text{bias}}$ exceeds the reduced cross-sectional critical current. |
| 10 | `test_solver_physics.py` | **Mesh & $E_0$ Convergence:** Verify monotonic convergence of $V(x_L, y_L)$ under mesh refinement ($h = 0.4 \to 0.2 \to 0.1\,\mu\text{m}$) and regularization reduction ($\epsilon_{\text{reg}} = 10^{-2} \to 10^{-3} \to 10^{-4}$). Also test spatial defect sensitivity: SLM scan peak aligns over a `with_defect` low-$J_{c0}$ spot. |
| 11 | `test_scanner.py` | **Scanner, Warm Start, IV & Lock-In:** (a) Serpentine warm-started `scan()` agrees with cold-start `evaluate()` at every grid point to **`< 1e-8` relative error**; (b) `iv_curve()` shows dark critical current onset matching analytical $I_c(T_0)$ and suppressed apparent $I_c$ under illumination; (c) `lockin_response(..., modulation="chopped")` equals exact Fourier scaling of `V_on - V_dark` (`< 1e-12`), and small-amplitude `sinusoidal` modulation matches chopped linear limit (`V(T0 + 2*dT_ac) - V(T0)` comparison). |
| 12 | `test_plotting.py` | **Headless Plotting Smoke Tests:** All 7 functions in `plotting.py` execute under `matplotlib` `"Agg"` backend without error and return valid `Figure`/`Axes` objects. |

### Final Acceptance Command
The coding agent must verify the completed implementation by executing:
```powershell
pytest -v
```
and running both scripts in `examples/` cleanly with non-blocking headless Matplotlib (`MPLBACKEND=Agg`).
