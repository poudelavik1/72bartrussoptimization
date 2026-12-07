"""
Differentiable 3D truss finite-element model in PyTorch.

Same physics and design rules as Problem_Call.ipynb:
  - 3 DOF per node, linear-elastic bar elements
  - weight = rho * sum(A_i * L_i)
  - displacement limit 5 mm
  - tension allowable 0.6*Fy, compression allowable from the AISC ASD
    column formula with r = 0.4993 * A_cm2**0.6777 (cm)

Because every step is written in torch, gradients of weight, displacements
and stress ratios with respect to the member areas come from autograd
(exact, no finite differences).

Constraint form used here (all are "g <= 0"):
  - displacement: one pair per free DOF and load case,  +u/lim - 1 and -u/lim - 1
  - tension:      sigma / (0.6 Fy) - 1
  - compression: -sigma / sigma_c(A) - 1
This feasible set is exactly the one in Problem_Call.ipynb
(max|U| <= lim and |sigma|/sigma_allow <= 1), but every function is smooth,
which suits gradient-based optimizers better than max() and abs().
"""
from pathlib import Path

import numpy as np
import torch

torch.set_default_dtype(torch.float64)

ROOT = Path(__file__).resolve().parent.parent

RHO_STEEL = 7850.0
FY = 400e6
E_BUCKLING = 210e9          # value the notebook uses inside the buckling formula
DISP_LIMIT = 0.005          # 5 mm
A_MIN = 500e-6
A_MAX = 12903e-6


def load_inputs(root=ROOT):
    coord = np.loadtxt(root / "COORD.csv", delimiter=",")
    memcon = np.loadtxt(root / "MEMCON.csv", delimiter=",", dtype=int) - 1
    memprop = np.loadtxt(root / "MEMPROP.csv", delimiter=",")
    dbdj = np.loadtxt(root / "DBDJ.csv", delimiter=",")
    loads = {
        f"LC{k}": np.loadtxt(root / f"FBDJ{k}.csv", delimiter=",")
        for k in (1, 2, 3)
    }
    return coord, memcon, memprop, dbdj, loads


class TrussModel:
    """Precomputes everything that does not depend on the areas."""

    def __init__(self, coord, memcon, E, dbdj, fbdj_list):
        coord = np.asarray(coord, float)
        memcon = np.asarray(memcon, int)
        E = np.asarray(E, float)
        nj, ne = coord.shape[0], memcon.shape[0]
        ndof = 3 * nj

        fixed = np.unique([(int(n) - 1) * 3 + int(d) - 1 for n, d, *_ in dbdj])
        free = np.setdiff1d(np.arange(ndof), fixed)
        pos = -np.ones(ndof, int)
        pos[free] = np.arange(free.size)

        L = np.zeros(ne)
        # Unit stiffness K_e / A_e mapped to the free DOFs: (ne, nf, nf)
        Kunit = np.zeros((ne, free.size, free.size))
        # Stress operator: sigma_e = Bsig[e] @ u_free  (independent of A)
        Bsig = np.zeros((ne, free.size))
        for e, (n1, n2) in enumerate(memcon):
            d = coord[n2] - coord[n1]
            L[e] = np.linalg.norm(d)
            c = d / L[e]
            k3 = E[e] / L[e] * np.outer(c, c)
            ke = np.block([[k3, -k3], [-k3, k3]])
            b = np.r_[-c, c] * E[e] / L[e]
            dofs = np.r_[3 * n1:3 * n1 + 3, 3 * n2:3 * n2 + 3]
            p = pos[dofs]
            m = p >= 0
            Kunit[e][np.ix_(p[m], p[m])] += ke[np.ix_(m, m)]
            Bsig[e, p[m]] = b[m]

        F = np.zeros((free.size, len(fbdj_list)))
        for j, fbdj in enumerate(fbdj_list):
            full = np.zeros(ndof)
            for n, d, v in np.asarray(fbdj, float):
                full[(int(n) - 1) * 3 + int(d) - 1] += v
            F[:, j] = full[free]

        self.coord, self.memcon = coord, memcon
        self.ne, self.nj, self.free = ne, nj, free
        self.L = torch.tensor(L)
        self.Kunit = torch.tensor(Kunit)
        self.Bsig = torch.tensor(Bsig)
        self.F = torch.tensor(F)
        self.n_lc = F.shape[1]
        self.n_solves = 0      # FE solves done (one per load case per analysis)

    # ---------------- analysis ----------------
    def stiffness(self, A):
        return torch.einsum("e,eij->ij", A, self.Kunit)

    def solve(self, A):
        """Free-DOF displacements, shape (nf, n_lc)."""
        self.n_solves += self.n_lc
        return torch.linalg.solve(self.stiffness(A), self.F)

    def stresses(self, U):
        return self.Bsig @ U                       # (ne, n_lc)

    def weight(self, A):
        return RHO_STEEL * torch.dot(A, self.L)

    # ---------------- design rules ----------------
    def sigma_compression(self, A):
        """AISC ASD allowable compressive stress (positive number)."""
        A_cm2 = A * 1e4
        r = torch.clamp(0.4993 * A_cm2 ** 0.6777 / 100.0, min=1e-9)
        lam = self.L / r
        Cc = np.sqrt(2 * np.pi**2 * E_BUCKLING / FY)
        inelastic = (1 - lam**2 / (2 * Cc**2)) * FY / (
            5 / 3 + 3 * lam / (8 * Cc) - lam**3 / (8 * Cc**3))
        elastic = 12 * np.pi**2 * E_BUCKLING / (23 * lam**2)
        return torch.where(lam < Cc, inelastic, elastic)

    def constraints(self, A, U=None):
        """All g <= 0 constraints as one flat vector."""
        if U is None:
            U = self.solve(A)
        sig = self.stresses(U)
        sc = self.sigma_compression(A).unsqueeze(1)
        g_disp = torch.cat([U / DISP_LIMIT - 1, -U / DISP_LIMIT - 1]).flatten()
        g_ten = (sig / (0.6 * FY) - 1).flatten()
        g_com = (-sig / sc - 1).flatten()
        return torch.cat([g_disp, g_ten, g_com])

    def report(self, A):
        """Exact FE check of a design, in the notebook's own terms."""
        A = torch.as_tensor(A, dtype=torch.float64)
        with torch.no_grad():
            U = torch.linalg.solve(self.stiffness(A), self.F)
            sig = self.stresses(U)
            sc = self.sigma_compression(A).unsqueeze(1)
            allow = torch.where(sig >= 0, torch.full_like(sig, 0.6 * FY), sc)
            sr = (sig.abs() / allow).max(dim=1).values
            g = self.constraints(A, U)
        return {
            "weight": float(self.weight(A)),
            "max_disp_mm": float(U.abs().max() * 1e3),
            "max_stress_ratio": float(sr.max()),
            "max_violation": float(torch.clamp(g, min=0).max()),
            "stress_ratio": sr.numpy(),
        }


def build_model(cases, root=ROOT):
    """cases: list like ["LC1"] (one case) or ["LC1","LC2","LC3"] (all at once)."""
    coord, memcon, memprop, dbdj, loads = load_inputs(root)
    return TrussModel(coord, memcon, memprop[:, 0], dbdj, [loads[c] for c in cases])
