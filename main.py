import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os
os.makedirs("results", exist_ok=True)

def compute_fft_spectrum(self)-> np.ndarray:
    fft_2d = np.fft.fft2(self.u - np.mean(self.u))
    fft_shift = npp.tff.fttshift(ftt_shift) ** 2
    return np.log1p(power_spectrum)
    
def find_equilibrium_newton():
    #Finds the exact steady state of the reaction kinetics using Newton's method.
    def jacobian(u, v):
        J11 = 1-2*u - 3*v/((1+3*u)**2)
        J12 = -3*u/(1+3*u)
        J21 = 3*v/((1+3*u)**2)
        J22 = 3*u/(1+3*u) - 0.4
        return np.array([[J11, J12], [J21, J22]])
    def F(u, v):
        return np.array([
            u*(1-u) - (3*u*v)/(1+3*u),
            (3*u*v)/(1+3*u) - 0.4*v
        ])
    u_guess, v_guess = 0.2, 0.4
    for _ in range(10):
        F_val = F(u_guess, v_guess)
        J = jacobian(u_guess, v_guess)
        delta = np.linalg.solve(J, -F_val)
        u_guess += delta[0]
        v_guess += delta[1]
    return u_guess, v_guess
# =====================================================================
# TOPIC XV - PART 1: ODE WITH HARVESTING
# ---------------------------------------------------------------------
# Model: du/dt = r * u * (1 - u/K) - h * u
#
#   r : per-capita growth rate (1/time)
#   K : carrying capacity (maximum sustainable population)
#   h : harvesting rate (1/time); harvests a fraction h of u per unit time
#   u : population size at time t
#
# Analytical facts:
#   - Equilibrium (for h < r):  u* = K * (1 - h/r)
#   - Extinction if h >= r:     u(t) -> 0
#   - Critical harvesting:      h_c = r
#
# Numerical methods implemented (for comparison):
#   - RK4            (4th order, reference solver)
#   - Explicit Euler (1st order, coarse - to show error vs RK4)
#   - Implicit Euler (backward Euler, solved with Newton's method)
# =====================================================================

def ode_harvest_rhs(u, r, K, h):
    """Right-hand side f(u) = r*u*(1 - u/K) - h*u of the harvesting ODE."""
    return r * u * (1.0 - u / K) - h * u


def exact_harvest_solution(t, u0, r, K, h):
    a = r - h
    b = r / K
    if abs(a) < 1e-14:
        return u0 / (1.0 + b * u0 * t)
    return (a / b) / (1.0 + (a / (b * u0) - 1.0) * np.exp(-a * t))


def integrate_harvest_ode(u0, t_end, dt, r, K, h, method="rk4"):
    t = np.arange(0.0, t_end + 0.5 * dt, dt)
    u = np.zeros_like(t)
    u[0] = u0

    for n in range(len(t) - 1):
        hdt = t[n + 1] - t[n]
        un = u[n]

        if method == "euler":
             # Explicit Euler: u_{n+1} = u_n + h*dt * f(u_n)
            u[n + 1] = un + hdt * ode_harvest_rhs(un, r, K, h)

        elif method == "rk4":
            # Classical RK4: weighted average of 4 slope estimates
            k1 = ode_harvest_rhs(un, r, K, h)
            k2 = ode_harvest_rhs(un + 0.5 * hdt * k1, r, K, h)
            k3 = ode_harvest_rhs(un + 0.5 * hdt * k2, r, K, h)
            k4 = ode_harvest_rhs(un + hdt * k3, r, K, h)
            u[n + 1] = un + hdt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0

        elif method == "implicit":
            # Backward Euler via Newton's method (Lecture 9)
            # Backward Euler: solve F(y) = y - u_n - dt*f(y) = 0 for y
            # with Newton's method. Newton update:
            #     y <- y - F(y) / F'(y)
            # where F'(y) = 1 - dt * df/dy  (df/dy = r(1-2y/K) - h)
            y = un
            for _ in range(30):
                F = y - un - hdt * ode_harvest_rhs(y, r, K, h)
                dF = 1.0 - hdt * (r * (1.0 - 2.0 * y / K) - h)
                y -= F / dF
                if abs(F) < 1e-13:
                    break
            u[n + 1] = y

    return t, u
class SpatialDiffusionEngine:
    """
    Autonomous 2D Reaction-Diffusion-Advection Simulator.
    Tuned to the Hopf Bifurcation regime: guaranteed to generate perpetual 
    traveling waves and chasing packs without ever smoothing out.
    """
    
    def __init__(self, nx: int, ny: int, dx: float, dy: float, Du: float, Dv: float, chi: float = 0.5):
        self.nx = nx
        self.ny = ny
        self.dx = dx
        self.dy = dy
        self.Du = Du
        self.Dv = Dv
        self.chi = chi
        
        self.u = np.zeros((nx, ny))
        self.v = np.zeros((nx, ny))

    def set_initial_conditions(self, u_init: np.ndarray, v_init: np.ndarray):
        self.u = u_init.copy()
        self.v = v_init.copy()

    def laplacian_2d_isotropic_9pt(self, grid: np.ndarray) -> np.ndarray:
        # 9-point isotropic discrete Laplacian (O(dx^2 + dy^2) error)
        dx2 = self.dx ** 2
        
        ortho = (
            np.roll(grid, 1, axis=0) + np.roll(grid, -1, axis=0) +
            np.roll(grid, 1, axis=1) + np.roll(grid, -1, axis=1)
        )
        diag = (
            np.roll(np.roll(grid, 1, axis=0), 1, axis=1) +
            np.roll(np.roll(grid, 1, axis=0), -1, axis=1) +
            np.roll(np.roll(grid, -1, axis=0), 1, axis=1) +
            np.roll(np.roll(grid, -1, axis=0), -1, axis=1)
        )
        
        return (4.0 * ortho + 1.0 * diag - 20.0 * grid) / (6.0 * dx2)

    def compute_advection_divergence(self, v: np.ndarray, u: np.ndarray) -> np.ndarray:
        """
        Strictly mass-conservative Upwind Finite Volume scheme for div(v * chi * grad(u)).
        Calculates exact fluxes at cell interfaces to eliminate all numerical grid-locking.
        """
        #1. Prey gradients at cell interfaces (i+1/2, j+1/2)
        grad_u_x_half = (np.roll(u, -1, axis=0) - u) / self.dx
        grad_u_y_half = (np.roll(u, -1, axis=1) - u) / self.dy

        # 2. upwind hunter concentration at interfaces based on flow direction
        v_x_half = np.where(grad_u_x_half > 0, v, np.roll(v, -1, axis=0))
        v_y_half = np.where(grad_u_y_half > 0, v, np.roll(v, -1, axis=1))

        # 3. Advective fluxes crossing the interfaces
        flux_x_half = self.chi * v_x_half * grad_u_x_half
        flux_y_half = self.chi * v_y_half * grad_u_y_half

        # 4. net flux divergence into each cell (F_out - F_in) / dx
        div_flux_x = (flux_x_half - np.roll(flux_x_half, 1, axis=0)) / self.dx
        div_flux_y = (flux_y_half - np.roll(flux_y_half, 1, axis=1)) / self.dy

        return div_flux_x + div_flux_y

    def rhs(self, u, v):
        lap_u = self.laplacian_2d_isotropic_9pt(u)
        lap_v = self.laplacian_2d_isotropic_9pt(v)
        adv_v = -self.compute_advection_divergence(v, u)

        predation = (3.0 * u * v) / (1.0 + 3.0 * u)
        ru = u * (1.0 - u) - predation
        rv = predation - 0.4 * v

        du = self.Du * lap_u + ru
        dv = self.Dv * lap_v + adv_v + rv
        return du, dv

    def step_explicit(self, dt: float = 0.05):
        # CFL stability check (diffusion-limited)
        max_dt = min(self.dx**2, self.dy**2) / (4.0 * max(self.Du, self.Dv))
        if dt > max_dt:
            raise ValueError(f"dt={dt} exceeds CFL limit ({max_dt:.6f})!!")

        u, v = self.u, self.v
        k1u, k1v = self.rhs(u, v)
        k2u, k2v = self.rhs(u + 0.5 * dt * k1u, v + 0.5 * dt * k1v)
        k3u, k3v = self.rhs(u + 0.5 * dt * k2u, v + 0.5 * dt * k2v)
        k4u, k4v = self.rhs(u + dt * k3u, v + dt * k3v)

        self.u = u + dt * (k1u + 2 * k2u + 2 * k3u + k4u) / 6.0
        self.v = v + dt * (k1v + 2 * k2v + 2 * k3v + k4v) / 6.0

# =====================================================================
# TOPIC XV - PART 2 & 3: 2D PDE WITH DIFFUSION AND ROUGH TERRAIN
# ---------------------------------------------------------------------
# Model (in 2D):
#   du/dt = r*u*(1 - u/K) - h*u + div( D(x, y) * grad u )
#
#   Part 2 : D(x,y) = D0             (uniform diffusion)
#   Part 3 : D(x,y) = D0 * (1 + sin(2*pi*x) * cos(2*pi*y))   (smooth)
#            D(x,y) = 0 inside circle of radius sqrt(0.1)     (obstacle)
#                     D0 outside
#
# Numerical treatment:
#   - Spatial discretization: cell-centered conservative finite volumes
#     on an N x N grid over [0, 1] x [0, 1]
#   - Neumann no-flux boundaries (zero flux across domain edges)
#   - Face coefficient = harmonic mean of neighbouring D values
#     -> conservative for variable D, and blocks flux into obstacle (D=0)
#   - Time integration (IMEX): implicit diffusion + explicit reaction,
#     solved with red-black Gauss-Seidel
#
# Parameters:
#   r, K, h : reaction/harvesting (same as Part 1)
#   D0      : base diffusion coefficient
#   dx, dy  : grid spacing (dx = dy = 1/N)
# =====================================================================
def harmonic_mean(a, b):
    denom = a + b
    safe = np.where(denom > 0.0, denom, 1.0)
    hm = 2.0 * a * b / safe
    return np.where((a > 0.0) & (b > 0.0), hm, 0.0)


class HuntingDiffusionEngine:
    """
    Topic XV core: du/dt = r u (1 - u/K) - h u + div(D(x,y) grad u)
    Conservative finite-volume diffusion, no-flux Neumann boundaries.
    Same style as SpatialDiffusionEngine but single-species.
    """

    def __init__(self, nx, ny, dx, dy, D0, r, K, h, terrain="uniform"):
        self.nx = nx
        self.ny = ny
        self.dx = dx
        self.dy = dy
        self.D0 = D0
        self.r = r
        self.K = K
        self.h = h
        self.terrain = terrain

        self.u = np.zeros((nx, ny))
        self.X, self.Y = self.cell_centers()
        self.D = self.build_D_field(terrain)

    def cell_centers(self):
        x = (np.arange(self.nx) + 0.5) * self.dx
        y = (np.arange(self.ny) + 0.5) * self.dy
        X, Y = np.meshgrid(x, y, indexing="ij")
        return X, Y

    def build_D_field(self, terrain):
        X, Y = self.X, self.Y
        if terrain == "uniform":
            return np.full_like(X, self.D0)
        if terrain == "smooth":
            return self.D0 * (1.0 + np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y))
        if terrain == "obstacle":
            inside = (X - 0.5) ** 2 + (Y - 0.5) ** 2 <= 0.1
            return np.where(inside, 0.0, self.D0)
        raise ValueError("terrain must be uniform, smooth, or obstacle")

    def initial_condition(self, u0=1.0):
        return u0 * np.exp(-((self.X - 0.5) ** 2 + (self.Y - 0.5) ** 2) / 0.02)

    def face_coefficients(self):
        Cx = harmonic_mean(self.D[:-1, :], self.D[1:, :]) / self.dx**2
        Cy = harmonic_mean(self.D[:, :-1], self.D[:, 1:]) / self.dy**2
        return Cx, Cy

    def weighted_neighbor_sum(self, u, Cx, Cy):
        s = np.zeros_like(u)
        s[:-1, :] += Cx * u[1:, :]
        s[1:, :] += Cx * u[:-1, :]
        s[:, :-1] += Cy * u[:, 1:]
        s[:, 1:] += Cy * u[:, :-1]
        return s

    def div_D_grad_u(self, u):
        Cx, Cy = self.face_coefficients()
        s = self.weighted_neighbor_sum(u, Cx, Cy)
        # sum of face coefficients per cell (so diffusion is -sumC*u + neighbour sum)
        sumC = np.zeros_like(u)
        sumC[:-1, :] += Cx
        sumC[1:, :] += Cx
        sumC[:, :-1] += Cy
        sumC[:, 1:] += Cy

        return s - sumC * u

    def reaction(self, u):
        """Local reaction: logistic growth minus harvesting."""
        return self.r * u * (1.0 - u / self.K) - self.h * u

    def rhs(self, u):
        """Right-hand side of the PDE: reaction + diffusion."""
        return self.reaction(u) + self.div_D_grad_u(u)

    def step_euler(self, dt):
        """Explicit Euler step with CFL check for stability."""
        Dmax = np.max(self.D)
        dt_max = min(self.dx, self.dy) ** 2 / (4.0 * max(Dmax, 1e-12))
        if dt > dt_max:
            raise ValueError(f"dt={dt} exceeds explicit CFL limit {dt_max:.6f}")
        self.u = self.u + dt * self.rhs(self.u)

    def step_rk4(self, dt):
        """Classical RK4 step on the full PDE RHS (kept for comparison)."""
        u = self.u
        k1 = self.rhs(u)
        k2 = self.rhs(u + 0.5 * dt * k1)
        k3 = self.rhs(u + 0.5 * dt * k2)
        k4 = self.rhs(u + dt * k3)
        self.u = u + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0

    def step_implicit_gauss_seidel(self, dt, tol=1e-8, max_iter=300):
        """IMEX: implicit diffusion, explicit reaction, red-black Gauss-Seidel."""
        Cx, Cy = self.face_coefficients()
        sumC = np.zeros_like(self.u)
        sumC[:-1, :] += Cx
        sumC[1:, :] += Cx
        sumC[:, :-1] += Cy
        sumC[:, 1:] += Cy
        diag = 1.0 + dt * sumC

        b = self.u + dt * self.reaction(self.u)
        u = self.u.copy()

        I, J = np.indices(u.shape)
        red = ((I + J) % 2 == 0)
        black = ~red

        for it in range(max_iter):
            maxdiff = 0.0
            for mask in (red, black):
                s = self.weighted_neighbor_sum(u, Cx, Cy)
                u_new = (b + dt * s) / diag
                diff = np.max(np.abs(u_new[mask] - u[mask])) if np.any(mask) else 0.0
                maxdiff = max(maxdiff, diff)
                u[mask] = u_new[mask]
            if maxdiff < tol:
                break

        self.u = u
        return it + 1

    def mass(self):
        return np.sum(self.u) * self.dx * self.dy

def setup_unstable_landscape(grid_size=150):
    """
    Sets up a flat equilibrium field disturbed by a single center seed.
    Because the kinetics are unstable, this single seed will autonomously rupture
    into endless, propagating waves and chasing fronts.
    """
    # Use newton method to find the exact unstable equilibrium point
    u_eq, v_eq = find_equilibrium_newton()
    print(f"Unstable equilibrium point found: u_eq={u_eq:.4f}, v_eq={v_eq:.4f}")
    u0 = np.full((grid_size, grid_size), u_eq)
    v0 = np.full((grid_size, grid_size), v_eq)
    
    
    #single heavy disturbance in the center to kickstart the endless wave cascade
    cx, cy = grid_size // 2, grid_size // 2
    r = 10
    y, x = np.ogrid[-cx:grid_size-cx, -cy:grid_size-cy]
    mask = x*x + y*y <= r*r
    
    u0[mask] = 0.8
    v0[mask] = 0.1

    #Add minor noise to break perfect symmetry
    np.random.seed(42)
    u0 += 0.02 * np.random.randn(grid_size, grid_size)
    v0 += 0.02 * np.random.randn(grid_size, grid_size)

    return np.clip(u0, 0, 1), np.clip(v0, 0, 1)


def create_simulation_gif(engine, total_frames=150, steps_per_frame=40, dt=0.05, filename="simulation.gif"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    im_u = axes[0].imshow(engine.u, cmap='Greens', origin='lower', vmin=0, vmax=1.0)
    axes[0].set_title('Prey Density (u)')
    fig.colorbar(im_u, ax=axes[0])
    
    im_v = axes[1].imshow(engine.v, cmap='Reds', origin='lower', vmin=0, vmax=0.8)
    axes[1].set_title('Hunter Density (v)')
    fig.colorbar(im_v, ax=axes[1])

    spectrum0 = engine.compute_fft_spectrum()
    im_fft =axes[2].imshow(spectrum0, cmap='magma', origin='lower')
    axes[2].set_title('2D FFT Power Spectrum log|F(u)|')
    fig.colorbar(im_fft, ax = axes[2])
    
    title_text = fig.suptitle("Time step: 0")
    plt.tight_layout()

    global_step = 0

    def update(frame):
        nonlocal global_step
        for _ in range(steps_per_frame):
            global_step += 1
            engine.step_explicit(dt=dt)
            
        im_u.set_data(engine.u)
        im_v.set_data(engine.v)

        spec = engine.compute_fft_spectrum()
        im_fft.set_data(spec)
        im_fft.set_clim(vmin=spec.min(), vmax=spec.max())
        
        title_text.set_text(f"Time step: {global_step}")
        return im_u, im_v, title_text

    print("Generating perpetual Hopf wave animation...")
    anim = FuncAnimation(fig, update, frames=total_frames, interval=50, blit=False)
    anim.save(filename, writer='pillow', fps=20)
    plt.close()
    print(f"Saved dynamic GIF to {filename}!!")

# =====================================================================
# TOPIC XV – RUNNERS: Part 1, Part 2+3, stability/conservation
# =====================================================================

def plot_snapshots(snapshots, times, steps, title, filename):
    fig, axes = plt.subplots(1, len(times), figsize=(4.2 * len(times), 4))
    if len(times) == 1:
        axes = [axes]
    for ax, t, st in zip(axes, times, steps):
        im = ax.imshow(
            snapshots[st], origin="lower", extent=[0, 1, 0, 1],
            cmap="viridis", vmin=0, vmax=1.0
        )
        ax.set_title(f"t = {t:.1f}")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()

def create_heatmap_gif(frames, times, title, filename,
                       vmin=0.0, vmax=1.0, fps=15):
    """Animate a list of 2D heatmaps as a GIF."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(frames[0], origin="lower", extent=[0, 1, 0, 1],
                   cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    title_text = ax.set_title(f"{title}, t = {times[0]:.2f}")
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()

    def update(frame_idx):
        im.set_data(frames[frame_idx])
        title_text.set_text(f"{title}, t = {times[frame_idx]:.2f}")
        return im, title_text

    anim = FuncAnimation(fig, update, frames=len(frames),
                         interval=int(1000 / fps), blit=False)
    anim.save(filename, writer='pillow', fps=fps)
    plt.close()
    print(f"Saved GIF to {filename}")


def create_comparison_gif(frames_dict, times, title, filename,
                          vmin=0.0, vmax=1.0, fps=15):
    """Animate a multi-panel comparison (uniform / smooth / obstacle) as GIF."""
    terrains = list(frames_dict.keys())
    n = len(terrains)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.5))
    if n == 1:
        axes = [axes]

    ims = []
    for ax, terrain in zip(axes, terrains):
        im = ax.imshow(frames_dict[terrain][0], origin="lower",
                       extent=[0, 1, 0, 1], cmap="viridis",
                       vmin=vmin, vmax=vmax)
        ax.set_title(terrain)
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ims.append(im)

    fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    title_text = fig.suptitle(f"{title}, t = {times[0]:.2f}")
    plt.tight_layout()

    def update(frame_idx):
        for im, terrain in zip(ims, terrains):
            im.set_data(frames_dict[terrain][frame_idx])
        title_text.set_text(f"{title}, t = {times[frame_idx]:.2f}")
        return ims + [title_text]

    anim = FuncAnimation(fig, update, frames=len(times),
                         interval=int(1000 / fps), blit=False)
    anim.save(filename, writer='pillow', fps=fps)
    plt.close()
    print(f"Saved GIF to {filename}")

def run_part1_ode_analysis():
    """
    Part 1 deliverable: solve du/dt = r*u*(1-u/K) - h*u for many (r, K, h)
    parameter combinations using RK4 (plus Euler + implicit for comparison)
    and save results/part1_ode_analysis.png (3 panels: vary h, vary r, vary K).
    """
    print("\n=== PART 1: ODE with harvesting ===")
    u0 = 0.1
    t_end = 30.0
    dt = 0.05

    r, K, h = 0.5, 1.0, 0.1
    t, u_rk = integrate_harvest_ode(u0, t_end, dt, r, K, h, "rk4")
    t_e, u_eu = integrate_harvest_ode(u0, t_end, 0.5, r, K, h, "euler")
    u_ex = exact_harvest_solution(t, u0, r, K, h)

    print(f"RK4 max error vs exact: {np.max(np.abs(u_rk - u_ex)):.3e}")
    print(f"Euler max error vs exact: {np.max(np.abs(u_eu - u_ex[::10])):.3e}")
    print(f"Equilibrium u* = K(1-h/r) = {K * (1.0 - h / r):.4f}")
    print(f"Extinction threshold: h_c = r = {r}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    for hval in [0.0, 0.1, 0.25, 0.45, 0.5, 0.55]:
        tt, uu = integrate_harvest_ode(u0, t_end, dt, 0.5, 1.0, hval)
        axes[0].plot(tt, uu, label=f"h={hval}")
    axes[0].set_title("Vary harvesting h (r=0.5, K=1)")
    axes[0].set_xlabel("t"); axes[0].set_ylabel("u(t)")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    for rval in [0.1, 0.15, 0.2, 0.3, 0.5, 0.8]:
        tt, uu = integrate_harvest_ode(u0, t_end, dt, rval, 1.0, 0.2)
        axes[1].plot(tt, uu, label=f"r={rval}")
    axes[1].set_title("Vary growth r (K=1, h=0.2)")
    axes[1].set_xlabel("t"); axes[1].set_ylabel("u(t)")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    for Kval in [0.2, 0.5, 1.0, 2.0]:
        tt, uu = integrate_harvest_ode(u0, t_end, dt, 0.5, Kval, 0.1)
        axes[2].plot(tt, uu, label=f"K={Kval}")
    axes[2].set_title("Vary carrying capacity K (r=0.5, h=0.1)")
    axes[2].set_xlabel("t"); axes[2].set_ylabel("u(t)")
    axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/part1_ode_analysis.png", dpi=150)
    plt.close()


def run_part2_part3():
    """
    Part 2 + Part 3 deliverables:
      - Part 2: uniform diffusion PDE solved with IMEX backward Euler,
        heatmap snapshots saved as results/part2_uniform_heatmaps.png
        and results/part2_uniform_diffusion.gif
      - Part 3: same PDE with smooth and obstacle terrain fields,
        compared with uniform in results/part3_terrain_comparison.png
        and results/part3_terrain_comparison.gif, plus per-terrain GIFs
        and final profile/mass comparison PNG.
    """
    print("\n=== PART 2 & 3: PDE with diffusion and terrain ===")
    N = 64
    dx = dy = 1.0 / N
    D0 = 0.02
    r, K, h = 0.5, 1.0, 0.1
    dt = 0.02
    nsteps = 100
    times = [0.0, 0.5, 1.0, 2.0]
    steps = [0, 25, 50, 100]

    engines, snapshots, masses, gif_frames = {}, {}, {}, {}
    save_every = 2   # capture a GIF frame every N steps

    for terrain in ("uniform", "smooth", "obstacle"):
        eng = HuntingDiffusionEngine(N, N, dx, dy, D0, r, K, h, terrain)
        eng.u = eng.initial_condition(u0=1.0)

        snaps = {0: eng.u.copy()}
        mass = [eng.mass()]
        gif_frames[terrain] = [eng.u.copy()]

        for step in range(1, nsteps + 1):
            eng.step_implicit_gauss_seidel(dt=dt, tol=1e-8, max_iter=300)
            if step in steps:
                snaps[step] = eng.u.copy()
            if step % save_every == 0:
                gif_frames[terrain].append(eng.u.copy())
            mass.append(eng.mass())

        engines[terrain] = eng
        snapshots[terrain] = snaps
        masses[terrain] = np.array(mass)

    # Part 2: uniform diffusion heatmaps
    plot_snapshots(
        snapshots["uniform"], times, steps,
        "Part 2: Uniform diffusion (Neumann no-flux)",
        "results/part2_uniform_heatmaps.png"
    )

    # Part 3: terrain comparison heatmaps
    comp_times = [0.0, 1.0, 2.0]
    comp_steps = [0, 50, 100]
    fig, axes = plt.subplots(3, 3, figsize=(11, 10))

    for i, terrain in enumerate(("uniform", "smooth", "obstacle")):
        for j, (t, st) in enumerate(zip(comp_times, comp_steps)):
            ax = axes[i, j]
            im = ax.imshow(
                snapshots[terrain][st], origin="lower", extent=[0, 1, 0, 1],
                cmap="viridis", vmin=0, vmax=1.0
            )
            ax.set_title(f"{terrain}, t={t:.1f}")
            if j == 0:
                ax.set_ylabel("y")
            if i == 2:
                ax.set_xlabel("x")

    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
    plt.savefig("results/part3_terrain_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Profile + mass comparison
    mid = N // 2
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for terrain in ("uniform", "smooth", "obstacle"):
        u_final = engines[terrain].u
        axes[0].plot(engines[terrain].X[:, mid], u_final[:, mid], label=terrain)
    axes[0].set_title("Final profile along y=0.5")
    axes[0].set_xlabel("x"); axes[0].set_ylabel("u")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    tt = np.arange(nsteps + 1) * dt
    for terrain in ("uniform", "smooth", "obstacle"):
        axes[1].plot(tt, masses[terrain], label=terrain)
    axes[1].set_title("Total population over time")
    axes[1].set_xlabel("t"); axes[1].set_ylabel("int u dx dy")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/part3_profiles_mass.png", dpi=150)
    plt.close()

    # D fields
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, terrain in zip(axes, ("uniform", "smooth", "obstacle")):
        Df = engines[terrain].D
        im = ax.imshow(Df, origin="lower", extent=[0, 1, 0, 1], cmap="magma")
        ax.set_title(f"D field: {terrain}")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig("results/terrain_D_fields.png", dpi=150)
    plt.close()

    for terrain in ("uniform", "smooth", "obstacle"):
        print(f"{terrain}: mean final u = {np.mean(engines[terrain].u):.4f}")
            # --- GIF outputs ---
    print("\nGenerating GIF animations...")
    gif_steps = list(range(0, nsteps + 1, save_every))
    gif_times = [s * dt for s in gif_steps]

    # Part 2: uniform diffusion animation
    create_heatmap_gif(
        gif_frames["uniform"], gif_times,
        "Part 2: Uniform diffusion",
        "results/part2_uniform_diffusion.gif"
    )

    # Part 3: terrain comparison animation (3 panels side by side)
    create_comparison_gif(
        gif_frames, gif_times,
        "Part 3: Terrain comparison",
        "results/part3_terrain_comparison.gif"
    )

    # Part 3: individual terrain GIFs (bonus)
    for terrain in ("smooth", "obstacle"):
        create_heatmap_gif(
            gif_frames[terrain], gif_times,
            f"Part 3: {terrain} terrain",
            f"results/part3_{terrain}_terrain.gif"
        )


def run_stability_and_conservation():
    print("\n=== Stability / CFL / conservation checks ===")
    N = 64
    dx = dy = 1.0 / N
    D0 = 0.02

    # 1) Diffusion-only mass conservation (r = h = 0)
    eng = HuntingDiffusionEngine(N, N, dx, dy, D0, r=0.0, K=1.0, h=0.0, terrain="uniform")
    eng.u = eng.initial_condition(u0=1.0)
    m0 = eng.mass()

    for _ in range(100):
        eng.step_implicit_gauss_seidel(dt=0.02, tol=1e-10, max_iter=500)

    rel_err = abs(eng.mass() - m0) / m0
    print(f"Diffusion-only mass relative error: {rel_err:.3e}")

    # 2) Explicit Euler CFL demo: stable vs unstable
    dt_cfl = dx**2 / (4.0 * D0)
    print(f"Explicit CFL estimate dt_max ~ {dt_cfl:.6f}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, dt in (("stable (0.5*dt_cfl)", 0.5 * dt_cfl),
                      ("unstable (2*dt_cfl)", 2.0 * dt_cfl)):
        e = HuntingDiffusionEngine(N, N, dx, dy, D0, 0.5, 1.0, 0.1, terrain="uniform")
        e.u = e.initial_condition(u0=1.0)
        vals = [np.max(np.abs(e.u))]

        for _ in range(100):
            try:
                e.step_euler(dt)
            except ValueError:
                e.u = e.u + dt * e.rhs(e.u)

            val = np.max(np.abs(e.u))
            vals.append(val)
            if not np.isfinite(val) or val > 1e6:
                break

        ax.semilogy(np.arange(len(vals)), vals, label=label)

    ax.set_title("Explicit Euler stability / CFL demonstration")
    ax.set_xlabel("step")
    ax.set_ylabel("max |u|")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/pde_stability_check.png", dpi=150)
    plt.close()

if __name__ == "__main__":
    # DEV PROGRESSION NOTES:
    # Step 1: Implemented 9 point discrete Laplacian (O(h^2)) and Forward Euler
    # Step 2: Added Matplotlib animation saving to simulation.gif
    # Step 3: Resolved spatial field smoothing bug by tuning kinetics into a
    # Hopf Bifurcation regime (guarantees endless limit cycles)
    # Step 4: Resolved numerical gridlocking by replacing standard advection with
    # a strictly mass-conservative upwind finite volume interface flux
    # 5: Added 2D Fast Fourier spatial frequency power spectrum analysis


    # --- Topic XV core: Parts 1, 2, 3 ---
    run_part1_ode_analysis()
    run_part2_part3()
    run_stability_and_conservation()

    # --- Extension 2: two-species predator-prey + advection (original code) ---
    # (now correctly uses diffusion + upwind advection via the fixed step_explicit)
    grid_size = 150
    engine = SpatialDiffusionEngine(
        nx=grid_size, ny=grid_size, dx=1.0, dy=1.0,
        Du=0.08, Dv=0.08, chi=0.5
    )
    u0, v0 = setup_unstable_landscape(grid_size=grid_size)
    engine.set_initial_conditions(u0, v0)
    create_simulation_gif(engine, total_frames=400, steps_per_frame=20, dt=0.05)
