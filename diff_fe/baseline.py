"""
Loads the current method straight from Problem_Call.ipynb, so the comparison
runs the user's own code (truss_analyze, truss_weight, truss_constraints_ineq)
with the same SLSQP settings as run_one_case. Plotting and file export are
skipped so no existing result file is overwritten.
"""
import json
import sys
import time
import types

import numpy as np
from scipy.optimize import minimize

from truss_torch import ROOT, A_MIN, A_MAX, load_inputs


def load_notebook_namespace():
    src = "".join(
        json.load(open(ROOT / "Problem_Call.ipynb", encoding="utf-8"))["cells"][0]["source"])
    # Only export_results needs pandas, which is not installed here. Give the
    # import a stand-in, then remove it so other libraries never see it.
    stub = "pandas" not in sys.modules
    if stub:
        sys.modules["pandas"] = types.ModuleType("pandas")
    ns = {"__name__": "problem_call"}    # keeps its __main__ block from running
    try:
        exec(compile(src, "Problem_Call.ipynb", "exec"), ns)
    finally:
        if stub:
            del sys.modules["pandas"]
    return ns


def run_baseline(case, scale_factor=1e-4, maxiter=200, ftol=1e-6):
    ns = load_notebook_namespace()
    coord, memcon, memprop, dbdj, loads = load_inputs()
    fbdj = loads[case]
    E = memprop[:, 0]
    ne = memcon.shape[0]

    n_solves = [0]
    analyze = ns["truss_analyze"]

    def counted(*a, **k):
        n_solves[0] += 1
        return analyze(*a, **k)
    ns["truss_analyze"] = counted        # truss_constraints_ineq looks it up here

    lb = np.full(ne, A_MIN) / scale_factor
    ub = np.full(ne, A_MAX) / scale_factor
    x0 = np.clip(memprop[:, 5] / scale_factor, lb, ub)
    history, history_solves = [], []

    def objective(x):
        w = ns["truss_weight"](x * scale_factor, coord, memcon)
        history.append(w)
        history_solves.append(n_solves[0])   # FE analyses done so far
        return w

    def ineq(x):
        return -ns["truss_constraints_ineq"](x * scale_factor, coord, memcon, E, dbdj, fbdj)

    t0 = time.perf_counter()
    res = minimize(objective, x0, method="SLSQP", bounds=list(zip(lb, ub)),
                   constraints={"type": "ineq", "fun": ineq},
                   options={"maxiter": maxiter, "ftol": ftol, "disp": False})
    dt = time.perf_counter() - t0
    return {
        "A": res.x * scale_factor, "success": bool(res.success), "message": res.message,
        "iterations": int(res.nit), "fe_solves": n_solves[0], "time_s": dt,
        "history": history, "history_solves": history_solves,
    }
