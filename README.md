# SLM Simulator (`slm_sim`)

A 2D finite-element simulator and desktop application for **Low-Temperature Scanning Laser Microscopy (LTSLM / SLM)** of patterned superconducting thin-film microbridges and arbitrary GDSII device geometries.

Given a thin-film sample geometry, bath temperature $T_0$, bias current $I_{\text{bias}}$ (or voltage $V_{\text{bias}}$), and a focused laser spot at $(x_L, y_L)$, `slm_sim` computes:
- the local 2D temperature field $T(x,y) = T_0 + \Delta T(x,y; x_L, y_L)$,
- the electrostatic potential $\phi(x,y)$ and electric field $\mathbf{E}(x,y) = -\nabla\phi(x,y)$,
- the spatial separation into supercurrent $\mathbf{J}_s(x,y)$ and normal current $\mathbf{J}_n(x,y)$,
- the 4-wire probe voltage $V = \phi(V^+) - \phi(V^-)$, photoresponse $\Delta V(x_L, y_L) = V_{\text{on}} - V_{\text{dark}}$, 2D SLM raster maps, $I\text{–}V$ characteristics, and quasi-static lock-in harmonics.

---

## 1. How the Physics & Solver Work

### Why a Nonlinear DC Two-Fluid Model?
In textbook **linear AC** two-fluid electrodynamics, $\sigma(\omega, T) = \sigma_n - i/(\omega\mu_0\lambda^2)$, so taking the DC limit ($\omega \to 0$) gives an infinite superfluid conductivity ($\sigma_s \to \infty$). Under that linear limit, any superconducting bypass path around a localized laser hotspot shorts out the normal channel ($\mathbf{E} = \mathbf{0}$ everywhere), predicting zero voltage unless the hotspot spans the entire bridge cross-section.

In real DC-biased thin-film microbridges ($d \ll W, L$ and $W \gg \xi$), the dominant SLM contrast mechanism is **current diversion and crowding**:
1. The hotspot locally lowers $J_c(T)$ (or drives the illuminated core normal above $T_c$).
2. Supercurrent diverts around the hot or defective region, increasing the current density in the surrounding cooler film.
3. Wherever current crowding pushes $|\mathbf{J}|$ past the local critical current density $J_c(T)$, the superfluid channel saturates and excess current spills into the normal channel $\mathbf{J}_n = \sigma_n\mathbf{E}$, producing a measurable voltage drop $\Delta V$.

### Governing Equations & Constitutive Laws
In the thin-film continuum limit (sheet current $\mathbf{K} = d\,\mathbf{J}$), steady-state charge conservation reads:
$$\mathbf{E} = -\nabla\phi, \qquad \nabla \cdot \big(d(x,y)\,\mathbf{J}(\mathbf{E}, T)\big) = 0 \quad \text{in } \Omega,$$
with insulating zero-flux walls ($d\,\mathbf{J}\cdot\hat{\mathbf{n}} = 0$) along the sample perimeter and voltage-tap boundaries. Three constitutive laws are built in (`src/slm_sim/constitutive.py`):

1. **`SmoothTwoFluidModel` (Default)** — parallel normal Ohm channel + smoothly saturating supercurrent:
   $$\mathbf{J}(\mathbf{E}, T) = \sigma_n(T)\,\mathbf{E} + J_c(T)\,\frac{\mathbf{E}}{\sqrt{|\mathbf{E}|^2 + E_0^2}}.$$
   Here $E_0$ (default $10^{-3}\,\rho_n J_{c0}$) is a small regularization electric field controlling the sharpness of the depairing knee. Below $J_c(T)$, $|\mathbf{E}| \ll E_0$ and transport is essentially dissipationless; above $J_c(T)$, excess current enters the normal shunt $\sigma_n = 1/\rho_n$ with differential resistance approaching the normal-state resistance $R_N$.

2. **`PowerLawTwoFluidModel`** — smooth flux-creep $E\text{–}J$ power law ($n \ge 1$, criterion $E_c$) in parallel with the normal shunt:
   $$\mathbf{J}(\mathbf{E}, T) = \sigma_n(T)\,\mathbf{E} + J_c(T)\,E_c^{-1/n}\,\left(|\mathbf{E}|^2 + E_0^2\right)^{\frac{1/n - 1}{2}}\mathbf{E}.$$

3. **`LinearBolometricModel`** — purely ohmic resistive transition ($\mathbf{J}_s = \mathbf{0}$) with a smooth $\tanh$ resistivity curve $\rho(T)$ centered at $T_c$ (useful for bolometric / TES-like linear benchmarks).

For the superconducting models, $J_c(T) = 0$ for $T \ge T_c$, and for $T < T_c$ supports three temperature scalings (`jc_scaling`):
- `"gl"` (default): $J_{c0}(1 - T/T_c)^{\gamma}$ (default $\gamma = 1.5$),
- `"bardeen"`: $J_{c0}(1 - (T/T_c)^2)^{3/2}$,
- `"linear"`: $J_{c0}(1 - T/T_c)$.

Spatial inhomogeneities (weak links, constrictions, multi-material stacks) are represented directly on the mesh via per-cell maps (`Tc_map`, `Jc0_map`, `rho_n_map`, `thickness_map`, `lambda0_map`, `material_id_map`) or `MultiMaterialConstitutiveModel`.

### Variational Q1-FEM Transport Solver (`TransportSolver`)
Every constitutive law in `slm_sim` is constructed as the gradient of a **strictly convex** local power-density potential $W(|\mathbf{E}|, T)$ ($\nabla_{\mathbf{E}} W = \mathbf{J}$), with a $2 \times 2$ symmetric positive-definite (SPD) tangent conductivity tensor $\mathbf{D} = \partial\mathbf{J}/\partial\mathbf{E}$.

Consequently, the weak form minimizes a strictly convex global functional $\mathcal{F}[\phi]$ with a **unique global solution**:
- Discretized on a uniform Cartesian grid masked to the active film domain using **Q1 bilinear quadrilateral finite elements** and $2 \times 2$ Gauss quadrature.
- Solved by damped **Newton–Raphson** with Armijo backtracking line search, automatic Levenberg–Marquardt regularization fallback, and **$E_0$-homotopy continuation** (starting from a smoother larger $E_0$ when strongly nonlinear regimes require it).
- Supports three terminal boundary conditions (`BiasMode`):
  - `"current_equipotential"` (default): grounded drain ($\phi = 0$), floating equipotential source pad ($\phi = \phi_{\text{src}}$) with fixed total injected current $I_{\text{bias}}$ — realistic for low-resistance contact pads.
  - `"current_uniform"`: uniform injected sheet current density along the source edge.
  - `"voltage"`: fixed Dirichlet voltage $V_{\text{bias}}$ across source and drain.

### Optional 2D Self-Screening Mode (`ScreeningSolver`)
When the bridge width is comparable to or larger than the thin-film Pearl length $\Lambda(T) = 2\lambda^2(T)/d$, magnetic self-fields and kinetic inductance cause Meissner current crowding toward the film edges even in the zero-resistance state.

Enabling `ScreeningSolver` (via `screening=True` or the GUI checkbox) switches from potential-only transport to a **stream-function formulation** ($\mathbf{K} = \nabla \times (g\,\hat{\mathbf{z}})$, so $\nabla\cdot\mathbf{K} = 0$ identically):
- Top and bottom insulating boundaries fix the stream function difference $g_{\text{top}} - g_{\text{bot}} = I_{\text{bias}}$ ($g = \pm I_{\text{bias}}/2$).
- The solver minimizes the sum of the exact 2D **Biot–Savart magnetostatic energy** $\frac{1}{2}\mathbf{g}^T \mathbf{L}_{\text{mag}} \mathbf{g}$ (using exact rectangular self-inductance + $1/r$ mutual kernels) and a convex London–Pearl kinetic + dissipative screening energy envelope (parameterized by relaxation timescale $\tau_{\text{diss}} = \text{tau\_ratio}\,\tau_{\text{em}}$).
- After convergence, $\mathbf{E}$ is inverted from the constitutive law and the electrostatic potential $\phi$ is extracted by Helmholtz projection so 4-wire probe voltages work identically to `TransportSolver`.
- *Scope note:* `ScreeningSolver` requires a simply-connected 2D domain with two insulating banks between source and drain, current bias (`"current_equipotential"` or `"current_uniform"`), finite $\lambda_0$ on superconducting cells, and `SmoothTwoFluidModel` or `LinearBolometricModel`.

### Thermal Model & Quasi-Static Lock-In Demodulation
- **Decoupled Heating (`src/slm_sim/thermal.py`):** The laser imposes a prescribed profile $T(x, y) = T_0 + \Delta T(x, y; x_L, y_L)$ (`GaussianLaser`, `LorentzianLaser`, `UniformTemperature`, or `CallableThermalModel`). Joule self-heating ($\mathbf{J}\cdot\mathbf{E}$) back-reaction is not included in the current thermal model.
- **Lock-In Detection (`src/slm_sim/scanner.py`):** Models quasi-static kHz modulation where the film relaxes instantaneously relative to the modulation period:
  - `"chopped"`: solves laser-OFF and laser-ON states and returns the square-wave Fourier component at harmonic $k$ (`"fundamental_rms"`, `"fundamental_amp"`, or `"peak_to_peak"`).
  - `"sinusoidal"`: samples $T_0 + \Delta T_{\text{dc}} + \Delta T_{\text{ac}}\cos\theta$ across phase angles and extracts the $k$-th cosine harmonic.
- **Performance:** 2D raster scans use serpentine **warm-starting** from adjacent laser positions and optional multi-core row parallelism via `joblib`.

---

## 2. Installation

Requires **Python $\ge$ 3.11**. From the repository root:

```bash
# Core simulation package (numpy, scipy, matplotlib, joblib)
pip install -e .

# With the desktop GUI (adds PySide6 and Pillow)
pip install -e ".[gui]"

# With development/test tools (adds pytest)
pip install -e ".[dev,gui]"
```

Optional accelerators/exporters automatically used if installed: `gdstk` (faster GDSII parsing alongside the built-in pure-Python GDS reader) and `tifffile` (alongside Pillow for 32-bit float TIFF export).

---

## 3. Using the Desktop App (GUI)

Launch the application from any terminal in the environment:

```bash
slm-gui
# or
python -m slm_sim.gui
```

The GUI follows a **5-step workflow** across five tabs, with a top readiness bar, unit-switching menu (`Units` $\to$ Length `um`/`nm`, Current `uA`/`mA`/`A`, Voltage `uV`/`mV`/`V`), and full JSON+NPZ project **Save / Open / Recover Last Session** support (`File` menu or top toolbar):

1. **Tab 1 — `1. Sample Import`**
   - Choose a built-in **4-Wire Bridge**, **Rectangular Bridge**, or import a **GDSII (`.gds`)** layout.
   - Select and Z-order active GDS layers, crop a Region of Interest (ROI), choose the rasterization rule (`center`, `overlap`, or `area_50`), and set mesh resolution $\Delta x, \Delta y$.

2. **Tab 2 — `2. Materials`**
   - Assign built-in material presets (`NbN`, `Nb`, `Clean Nb`, `NbTiN`, `YBCO`, `Al`, `MoSi`, `WSi`, `MgB2`, `TiN`, `Pb`, `Normal Metal / Au`) per layer or customize $T_c$, $\rho_N$, $J_{c0}$, thickness $d$, $\lambda_0$, $\xi_0$, and $J_c(T)$ scaling.
   - Select the constitutive law (`SmoothTwoFluidModel`, `PowerLawTwoFluidModel`, or `LinearBolometricModel`).
   - Add localized circular or square $J_{c0}/T_c$ defects and preview $J_c(T)$ and $J(E)$ constitutive curves.

3. **Tab 3 — `3. Laser`**
   - Select **Gaussian**, **Lorentzian**, or **Uniform** heating.
   - Enter beam width using your preferred experimental convention (**FWHM**, **$1/e^2$ diameter**, **HWHM**, or **$\sigma$**) with live automatic conversion between all four.
   - Specify heating amplitude directly as $\Delta T_{\max}$ [K] or as optical power $P_{\text{opt}}$ [mW] $\times$ thermal coupling $\eta_{\text{th}}$ [K/mW], and inspect the 2D/1D temperature preview.

4. **Tab 4 — `4. Measurement`**
   - Choose **DC Photoresponse** or **Lock-In Demodulation** (`chopped` / `sinusoidal`, harmonic, output convention) and **Bias Mode** (`current_equipotential`, `current_uniform`, or `voltage`).
   - Interactively click or box-select $I^+/I^-$ current terminals and place point or segment $V^+/V^-$ (plus auxiliary) voltage probes directly on the discretized sample canvas.
   - Expand **Advanced Solver & Self-Screening** to tune Newton tolerances (`Default`, `Fast Preview`, `Strict`), toggle $E_0$-continuation, or enable **2D London–Pearl + Biot–Savart Self-Screening** (with automatic domain compatibility check).

5. **Tab 5 — `5. Results & Sweeps`**
   - **Left Pane (Dynamic Single-Spot):** Click anywhere on the sample or the scanned SLM map to solve and inspect $|J_s|$ & $|J_n|$, $T(x,y)$, $\phi(x,y)$, $|J|$, normal fraction $|J_n|/(|J_n|+|J_s|)$, or Joule dissipation $\mathbf{J}\cdot\mathbf{E}$, overlaid with current streamlines or quiver vectors. Compute **Dark vs. Illuminated $I\text{–}V$ and $dV/dI$ curves** at the active spot.
   - **Right Pane (Full SLM Scan & Sweeps):** Configure bath temperature $T_0$, bias, scan box, step sizes, warm-start, and `n_jobs` parallel workers, then run a full 2D raster scan ($\Delta V$, $V_{\text{probes}}$, $V_{\text{lockin}}$, $V_{\text{dc}}$, $\max T$). Run 1D line cuts or 1D/2D parameter sweeps over $T_0$, $I_{\text{bias}}$, or $\Delta T_{\max}$ with interactive frame playback.
   - **Export:** Save 2D field maps and scan maps as **raw 32-bit IEEE float TIFFs** (with JSON metadata sidecars), sweep stacks as **multi-page TIFFs**, $I\text{–}V$ / 1D sweeps as **CSV**, and plots as **PNG**.

---

## 4. Using the Python API

All SI quantities in the Python API use base SI units (`m`, `K`, `A`, `V`, `Ohm*m`, `A/m^2`).

### Quick Single-Spot & Raster Scan Example

```python
import numpy as np
from slm_sim import (
    LorentzianLaser,
    SLMSimulator,
    SampleGeometry,
    SmoothTwoFluidModel,
    nbn_preset,
    plot_slm_map,
    plot_summary,
)

# 1. Material, geometry (12 x 4 um 4-wire NbN bridge), and constitutive law
mat = nbn_preset()  # Tc=10 K, rho_n=1e-6 Ohm*m, Jc0=1e10 A/m^2, d=50 nm
geom = SampleGeometry.four_wire_bridge(L=12e-6, W=4e-6, L_v=8e-6, dx=0.25e-6, dy=0.25e-6)
geom = geom.with_defect(x_center=-1.5e-6, y_center=0.0, radius=1.0e-6, Jc0_factor=0.25, base_Jc0=mat.Jc0)
constitutive = SmoothTwoFluidModel(mat)

# 2. Prescribed laser heating profile & simulator
thermal = LorentzianLaser(delta_T_max=2.0, radius=1.2e-6)
sim = SLMSimulator(geom, thermal, constitutive, T0=8.0, I_bias=80e-6)

# 3. Single-spot photoresponse dV = V_on - V_dark
dV, on_res, dark_res = sim.photoresponse(x_L=-1.5e-6, y_L=0.0)
print(f"Delta V = {dV * 1e3:.3f} mV")
plot_summary(geom, on_res)

# 4. 2D SLM raster scan (serpentine warm-starting + multi-core option n_jobs=-1)
x_scan = np.linspace(-5.5e-6, 5.5e-6, 23)
y_scan = np.linspace(-1.5e-6, 1.5e-6, 7)
scan_res = sim.scan(x_scan, y_scan, warm_start=True, n_jobs=1)
plot_slm_map(scan_res, geometry=geom, quantity="delta_V")

# 5. Quasi-static lock-in scan & I-V curve
lockin_res = sim.lockin_scan(x_scan, y_scan, modulation="chopped", convention="fundamental_rms")
iv_dark = sim.iv_curve(np.linspace(0, 200e-6, 21), illuminated=False)
```

To enable **2D London–Pearl + Biot–Savart self-screening**, pass `screening=True` (or `screening=ScreeningConfig(...)`) to `SLMSimulator(...)`.

### Included Examples
Run the standalone example scripts or explore the walkthrough notebook in `examples/`:
- [examples/single_spot_demo.py](examples/single_spot_demo.py) — single-spot fields, current conservation check, Joule power, and Dark vs. Illuminated $I\text{–}V$ curves.
- [examples/slm_raster_scan_demo.py](examples/slm_raster_scan_demo.py) — 2D DC and chopped lock-in raster scans across a bridge with a localized $J_{c0}$ defect.
- [examples/slm_walkthrough.ipynb](examples/slm_walkthrough.ipynb) — interactive Jupyter walkthrough (with bias-current and temperature sweep animations).

---

## 5. Codebase Structure

| Path | Role |
| :--- | :--- |
| `src/slm_sim/types.py` | Immutable configs (`MaterialParameters`, `ProbeSpec`, `SolverConfig`, `ScreeningConfig`) and result dataclasses (`SimulationResult`, `ScanResult`, `IVCurveResult`, `LockInScanResult`) |
| `src/slm_sim/materials.py` | Built-in thin-film material library (`MATERIALS`, `nbn_preset`, `nb_preset`, `ybco_preset`, `mosi_preset`, etc.) and $\lambda(T)$, Pearl $\Lambda(T)$, $\xi(T)$ helpers |
| `src/slm_sim/geometry.py` | `SampleGeometry` (4-wire/rectangular builders, custom masks, terminals, probes, defects, property maps) |
| `src/slm_sim/thermal.py` | `GaussianLaser`, `LorentzianLaser`, `UniformTemperature`, and `CallableThermalModel` |
| `src/slm_sim/constitutive.py` | `SmoothTwoFluidModel`, `PowerLawTwoFluidModel`, `LinearBolometricModel`, and `MultiMaterialConstitutiveModel` with exact energy $W$, $\mathbf{J}$, and SPD tangent $\mathbf{D}$ |
| `src/slm_sim/solver.py` | `TransportSolver` — Q1-FEM assembly, damped Newton–Raphson, Armijo/LM, $E_0$-continuation, and probe interpolation |
| `src/slm_sim/screening.py` | `ScreeningSolver` — 2D stream-function London–Pearl + Biot–Savart self-screening solver + Helmholtz potential recovery |
| `src/slm_sim/measurement.py` | Probe potential extraction, cross-section current integration, normal fraction, Joule dissipation, and conservation checks |
| `src/slm_sim/scanner.py` | `SLMSimulator` — high-level single-spot, `photoresponse`, `scan`, `line_scan`, `iv_curve`, and `lockin_*` workflows |
| `src/slm_sim/plotting.py` | Matplotlib visualizations (`plot_geometry`, `plot_temperature`, `plot_currents`, `plot_potential`, `plot_slm_map`, `plot_iv_curve`, `plot_summary`) |
| `src/slm_sim/gui/` | PySide6 5-tab desktop app (`main_window.py`, `state.py`, `builder.py`, `gds_io.py`, `workers.py`, `export.py`, `tabs/`, `widgets/`) |
| `tests/` | Unit, physics-verification, and GUI end-to-end tests (`pytest`) |
