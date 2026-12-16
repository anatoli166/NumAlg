Székely Kolos Kadosa Y0OCW1
Frank Bercel IP3UQ8

Project: Hunting and Diffusion
Course: Introduction to Numerical Algorithms (BMETEEFBsPBNAL-00)

Project overview

This project studies a single-species population under the combined
influence of natural logistic growth, constant harvesting, and
spatial diffusion. The work follows Topic XV and is split into three
parts:

1. Part 1 — ODE with harvesting: `du/dt = r*u*(1 - u/K) - h*u`.
   Solved with several ODE integrators and validated against an exact
   solution. The equilibrium `u* = K*(1 - h/r)` and the extinction
   threshold `h_c = r` are demonstrated.
2. Part 2 — 2D PDE with diffusion: adds `+ D * Δu` on `[0,1]²`
   with Neumann no-flux boundaries and a Gaussian initial condition.
   Heatmaps and animations show how the blob spreads while reacting.
3. Part 3 — Rough terrain: replaces uniform diffusion with
   `div(D(x,y) grad u)`, using a smooth terrain `D = D0*(1 + sin(2πx)cos(2πy))`
   and an obstacle terrain with `D = 0` inside a central disk.
   We compare uniform vs smooth vs obstacle terrains.

An optional Extension 2 (two-species predator–prey with advection)
is also included at the end of the run.

---

Physical model

Part 1 – ODE
du/dt = r * u * (1 - u/K) - h * u

| Symbol | Meaning                     | Default |
|--------|-----------------------------|---------|
| `r`    | growth rate                 | 0.5     |
| `K`    | carrying capacity           | 1.0     |
| `h`    | harvesting rate             | 0.1     |
| `u`    | population                  | —       |

Analytical facts (used to validate the numerics):

- If `h < r`: stable equilibrium at `u* = K * (1 - h/r)`
- If `h >= r`: the population goes extinct (`u -> 0`)
- Critical harvesting rate: `h_c = r`

Part 2 – 2D PDE with uniform diffusion
∂u/∂t = r * u * (1 - u/K) - h * u + D * (∂²u/∂x² + ∂²u/∂y²)

- Domain: `[0,1] × [0,1]`
- Boundary condition: Neumann no-flux (`∂u/∂n = 0`) — implemented
  via conservative cell-centred finite volumes on an `N × N` grid
- Initial condition (Gaussian centred at (0.5, 0.5)):
u(x, y, 0) = u0 * exp(-((x-0.5)² + (y-0.5)²) / 0.02)

Part 3 – Rough terrain

Replace `D Δu` with the conservative form:
div(D(x, y) grad u)

Two terrain models are studied:

| Terrain | `D(x, y)` |
|---------|-----------|
| uniform | `D0` |
| smooth  | `D0 * (1 + sin(2πx) cos(2πy))` |
| obstacle| `0` inside `(x-0.5)² + (y-0.5)² <= 0.1`, else `D0` |

Face coefficients use the harmonic mean of neighbouring `D` values.
If either side has `D = 0` (obstacle edge), the flux is blocked
automatically — exactly the physical no-penetration condition.

---

Numerical methods used

- RK4 — reference 4th-order ODE solver for Part 1
- Explicit Euler — 1st-order baseline for Part 1 and CFL demo
- Implicit backward Euler (with Newton's method) — for the ODE
- IMEX backward Euler (implicit diffusion, explicit reaction)
  solved by red-black Gauss–Seidel — for Parts 2 and 3
- Newton's method — as inner nonlinear solver
- Conservative finite volumes with harmonic face averaging —
  for variable `D(x, y)`
- Neumann no-flux boundaries — implicitly handled by the FV scheme

---

Parameters used

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `N`       | 64    | grid size (Part 2/3) |
| `dx=dy`   | 1/64  | grid spacing |
| `r`       | 0.5   | growth rate |
| `K`       | 1.0   | carrying capacity |
| `h`       | 0.1   | harvesting rate |
| `D0`      | 0.02  | base diffusion coefficient |
| `dt`      | 0.02  | time step (Parts 2/3) |
| `nsteps`  | 100   | number of time steps (`t_end = 2.0`) |

---

How to run

pip install numpy matplotlib pillow
python main.py
