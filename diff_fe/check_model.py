"""
Checks that the PyTorch model matches Problem_Call.ipynb, and that its
autograd gradients match finite differences.
"""
import numpy as np
import torch

from baseline import load_notebook_namespace
from truss_torch import build_model, load_inputs

ns = load_notebook_namespace()
coord, memcon, memprop, dbdj, loads = load_inputs()
E = memprop[:, 0]
rng = np.random.default_rng(0)
A = rng.uniform(1e-3, 8e-3, memcon.shape[0])

worst = 0.0
for case in ("LC1", "LC2", "LC3"):
    m = build_model([case])
    U_ref, N_ref, _ = ns["truss_analyze"](coord, memcon, E, A, dbdj, loads[case])
    ns["truss_constraints_ineq"](A, coord, memcon, E, dbdj, loads[case])
    sr_ref = ns["MEMBER_STRESSRATIO"]

    At = torch.tensor(A)
    U = m.solve(At)
    U_full = np.zeros(3 * m.nj)
    U_full[m.free] = U[:, 0].detach().numpy()
    rep = m.report(At)
    e_u = np.abs(U_full - U_ref.ravel()).max() / np.abs(U_ref).max()
    e_s = np.abs(rep["stress_ratio"] - sr_ref).max()
    e_w = abs(rep["weight"] - ns["truss_weight"](A, coord, memcon))
    worst = max(worst, e_u, e_s)
    print(f"{case}: rel. disp error {e_u:.1e} | stress-ratio error {e_s:.1e} | weight error {e_w:.1e} kg")

# gradient check: autograd vs central differences on the constraints
m = build_model(["LC3"])
At = torch.tensor(A, requires_grad=True)
J = torch.autograd.functional.jacobian(m.constraints, At).numpy()
J_fd = np.zeros_like(J)
for i in range(A.size):
    h = 1e-7 * A[i]
    Ap, Am = A.copy(), A.copy()
    Ap[i] += h
    Am[i] -= h
    J_fd[:, i] = (m.constraints(torch.tensor(Ap)) - m.constraints(torch.tensor(Am))).numpy() / (2 * h)
e_g = np.abs(J - J_fd).max() / np.abs(J).max()
print(f"Gradient check (LC3, {J.shape[0]} constraints x {J.shape[1]} areas): rel. error {e_g:.1e}")
assert worst < 1e-8 and e_g < 1e-5, "model does not match"
print("OK")
