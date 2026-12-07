"""
Optimizers built on the differentiable truss model.

  diff_slsqp : same SLSQP as the notebook, but given exact autograd gradients
               of the weight and of every constraint (no finite differences).
  diff_adam  : Adam (the usual ML optimizer) on an augmented-Lagrangian loss,
               with an exact FE solve inside every step.
  pinn       : physics-informed neural network, "all-at-once" style.
               A small network predicts the nodal displacements; equilibrium
               K(A) u = F is not solved but enforced as a residual in the loss,
               together with weight and design constraints. No linear solver
               is used during training. The final areas are then checked with
               an exact FE analysis.
  pinn_polish: the PINN design used as the starting point of a short
               Diff-FE + SLSQP run ("polish" step), which removes the last
               few percent of extra weight with exact equilibrium and gradients.
"""
import time

import numpy as np
import torch
from scipy.optimize import minimize

from truss_torch import A_MAX, A_MIN, build_model

SCALE = 1e-4                       # same variable scaling as the notebook


def _x0(model, a0=0.012):
    return np.clip(np.full(model.ne, a0) / SCALE, A_MIN / SCALE, A_MAX / SCALE)


# ---------------------------------------------------------------------------
# 1) SLSQP with exact gradients
# ---------------------------------------------------------------------------
def diff_slsqp(cases, maxiter=200, ftol=1e-6, A0=None):
    """A0: optional starting areas [m^2]; default is the notebook's start (0.012 m^2)."""
    m = build_model(cases)
    cache = {}

    def evaluate(x):
        key = x.tobytes()
        if key not in cache:
            A = torch.tensor(x * SCALE)
            g = m.constraints(A)
            J = torch.autograd.functional.jacobian(m.constraints, A, vectorize=True) * SCALE
            cache.clear()
            cache[key] = (-g.detach().numpy(), -J.detach().numpy())
        return cache[key]

    Lw = (m.L * 7850.0 * SCALE).numpy()
    history, history_solves = [], []

    def objective(x):
        w = float(Lw @ x)
        history.append(w)
        history_solves.append(m.n_solves)    # FE analyses done so far
        return w

    lb, ub = np.full(m.ne, A_MIN / SCALE), np.full(m.ne, A_MAX / SCALE)
    t0 = time.perf_counter()
    x0 = _x0(m) if A0 is None else np.clip(np.asarray(A0) / SCALE, lb, ub)
    res = minimize(objective, x0, jac=lambda x: Lw, method="SLSQP",
                   bounds=list(zip(lb, ub)),
                   constraints={"type": "ineq",
                                "fun": lambda x: evaluate(x)[0],
                                "jac": lambda x: evaluate(x)[1]},
                   options={"maxiter": maxiter, "ftol": ftol, "disp": False})
    return {"A": res.x * SCALE, "success": bool(res.success), "message": res.message,
            "iterations": int(res.nit), "fe_solves": m.n_solves,
            "time_s": time.perf_counter() - t0, "history": history,
            "history_solves": history_solves}


# ---------------------------------------------------------------------------
# helpers for the Adam-based methods
# ---------------------------------------------------------------------------
def _areas(z):
    return A_MIN + (A_MAX - A_MIN) * torch.sigmoid(z)


def _z0(ne, a0=0.012):
    p = (a0 - A_MIN) / (A_MAX - A_MIN)
    return torch.full((ne,), float(np.log(p / (1 - p))))


def _al_term(g, lam, rho):
    """Powell-Hestenes-Rockafellar augmented Lagrangian for g <= 0."""
    return (torch.clamp(lam + rho * g, min=0) ** 2 - lam ** 2).sum() / (2 * rho)


# ---------------------------------------------------------------------------
# 2) Adam + augmented Lagrangian, exact FE inside
# ---------------------------------------------------------------------------
def diff_adam(cases, outer=40, inner=250, lr=0.05, rho0=1.0, rho_max=1e4, seed=0):
    torch.manual_seed(seed)
    m = build_model(cases)
    z = _z0(m.ne).requires_grad_(True)
    w_ref = float(m.weight(torch.full((m.ne,), 0.012)))
    with torch.no_grad():
        n_g = m.constraints(_areas(z)).numel()
    lam, rho = torch.zeros(n_g), rho0
    opt = torch.optim.Adam([z], lr=lr)
    history, history_solves, t0 = [], [], time.perf_counter()
    for _ in range(outer):
        for _ in range(inner):
            A = _areas(z)
            g = m.constraints(A)
            W = m.weight(A)
            loss = W / w_ref + _al_term(g, lam, rho)
            opt.zero_grad()
            loss.backward()
            opt.step()
            history.append(W.item())
            history_solves.append(m.n_solves)
        with torch.no_grad():
            g = m.constraints(_areas(z))
            lam = torch.clamp(lam + rho * g, min=0)
            rho = min(rho * 2.0, rho_max)
    A = _areas(z).detach().numpy()
    return {"A": A, "success": True, "message": "fixed step budget",
            "iterations": outer * inner, "fe_solves": m.n_solves,
            "time_s": time.perf_counter() - t0, "history": history,
            "history_solves": history_solves}


# ---------------------------------------------------------------------------
# 3) PINN (all-at-once: network displacements + residual of equilibrium)
# ---------------------------------------------------------------------------
class DispNet(torch.nn.Module):
    """(node coordinates, load-case one-hot) -> nodal displacement [m]."""

    def __init__(self, n_lc, width=64, depth=3, u_scale=1e-3):
        super().__init__()
        layers, d_in = [], 3 + n_lc
        for _ in range(depth):
            layers += [torch.nn.Linear(d_in, width), torch.nn.Tanh()]
            d_in = width
        layers.append(torch.nn.Linear(d_in, 3))
        self.net = torch.nn.Sequential(*layers)
        self.u_scale = u_scale

    def forward(self, x):
        return self.u_scale * self.net(x)


def pinn(cases, outer=120, inner=500, lr=2e-3, lr_z=0.2, rho0=1.0, rho_max=1e4,
         pretrain=5000, seed=0):
    # Settings were tuned on LC3 (see diff_fe/README.md). With smaller lr_z or
    # no pre-training the areas move too slowly and the design ends up far too heavy.
    torch.manual_seed(seed)
    m = build_model(cases)
    n_lc = m.n_lc
    coord = torch.tensor(m.coord)
    xn = (coord - coord.mean(0)) / coord.std(0)
    eye = torch.eye(n_lc)
    # inputs: one row per (load case, node)
    X = torch.cat([torch.cat([xn, eye[j].expand(m.nj, n_lc)], 1) for j in range(n_lc)])
    free = torch.tensor(m.free)

    net = DispNet(n_lc)
    z = _z0(m.ne).requires_grad_(True)
    f_ref = float(m.F.abs().max())
    w_ref = float(m.weight(torch.full((m.ne,), 0.012)))

    def displacements():
        u = net(X).reshape(n_lc, m.nj * 3)       # all DOFs, per load case
        return u[:, free].T                       # supports removed exactly -> (nf, n_lc)

    with torch.no_grad():
        U = displacements()
        n_g = m.constraints(_areas(z), U).numel()
        n_r = U.numel()
    lam, mu, rho = torch.zeros(n_g), torch.zeros(n_r), rho0
    history, t0 = [], time.perf_counter()

    # Stage 1 (optional): fit the network to equilibrium of the starting design,
    # so the design search starts from displacements that already satisfy K u = F.
    if pretrain:
        opt_net = torch.optim.Adam(net.parameters(), lr=lr)
        with torch.no_grad():
            K0 = m.stiffness(_areas(z))
        for _ in range(pretrain):
            r = ((K0 @ displacements() - m.F) / f_ref).flatten()
            loss = (r ** 2).sum()
            opt_net.zero_grad()
            loss.backward()
            opt_net.step()

    # Stage 2: areas and network together
    opt = torch.optim.Adam([{"params": net.parameters(), "lr": lr},
                            {"params": [z], "lr": lr_z}])
    for _ in range(outer):
        for _ in range(inner):
            A = _areas(z)
            U = displacements()
            r = ((m.stiffness(A) @ U - m.F) / f_ref).flatten()    # equilibrium residual
            g = m.constraints(A, U)
            W = m.weight(A)
            loss = (W / w_ref + _al_term(g, lam, rho)
                    + mu @ r + 0.5 * rho * (r ** 2).sum())
            opt.zero_grad()
            loss.backward()
            opt.step()
            history.append(W.item())
        with torch.no_grad():
            A, U = _areas(z), displacements()
            r = ((m.stiffness(A) @ U - m.F) / f_ref).flatten()
            lam = torch.clamp(lam + rho * m.constraints(A, U), min=0)
            mu = mu + rho * r
            rho = min(rho * 2.0, rho_max)

    with torch.no_grad():
        A = _areas(z)
        U_pinn = displacements()
        U_fe = torch.linalg.solve(m.stiffness(A), m.F)
        u_err = float((U_pinn - U_fe).abs().max() / U_fe.abs().max())
        res = float((((m.stiffness(A) @ U_pinn - m.F) / f_ref) ** 2).mean().sqrt())
    return {"A": A.numpy(), "success": True, "message": "fixed step budget",
            "iterations": outer * inner, "fe_solves": 0,
            "time_s": time.perf_counter() - t0, "history": history,
            "pinn_disp_error": u_err, "pinn_residual_rms": res}


# ---------------------------------------------------------------------------
# 4) PINN + polish
# ---------------------------------------------------------------------------
def pinn_polish(cases, A_pinn, maxiter=200, ftol=1e-6):
    """Start Diff-FE + SLSQP from the PINN's areas. Returns the SLSQP result;
    its fe_solves / time_s count only the polish step."""
    return diff_slsqp(cases, maxiter=maxiter, ftol=ftol, A0=A_pinn)
