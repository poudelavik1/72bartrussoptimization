"""
Runs the current method (Problem_Call.ipynb, SLSQP + finite differences) and
the three differentiable-FE / PINN methods on LC1, LC2 and LC3, checks every
final design with an exact FE analysis, and writes results to diff_fe/results/.

Also runs one extra case, "ALL": a single design that must satisfy LC1, LC2
and LC3 at the same time (the notebook optimizes each load case separately).

The PINN is run with 3 random seeds per case because its result changes
noticeably from run to run. Every PINN design is then polished by a short
Diff-FE + SLSQP run started from it (method "pinn_polish").
Figures for the report: make_figures.py.

    python run_comparison.py              # everything (about 25 min, mostly the PINN)
    python run_comparison.py --no-pinn    # rerun all but the PINN, keep saved PINN runs (about 2 min)
    python run_comparison.py --plot-only  # rewrite the tables from saved results
    python run_comparison.py --polish-only  # (re)run only the PINN polish step on saved PINN designs
    add --serial to run one job at a time (fair timings)
"""
import csv
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import run_baseline                       # noqa: E402
from methods import diff_adam, diff_slsqp, pinn, pinn_polish  # noqa: E402
from truss_torch import build_model                    # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
PINN_SEEDS = (0, 1, 2)
LABELS = {
    "baseline": "Current (SLSQP, finite diff.)",
    "diff_slsqp": "Diff-FE + SLSQP (exact grad.)",
    "diff_adam": "Diff-FE + Adam (aug. Lagrangian)",
    "pinn": "PINN (no FE solver)",
    "pinn_polish": "PINN + SLSQP polish",
}


def run_job(job):
    import torch
    torch.set_num_threads(1)          # one thread per worker process
    method, case, seed = job
    cases = ["LC1", "LC2", "LC3"] if case == "ALL" else [case]
    if method == "baseline":
        r = run_baseline(case)
    elif method == "pinn":
        r = pinn(cases, seed=seed)
    else:
        r = {"diff_slsqp": diff_slsqp, "diff_adam": diff_adam}[method](cases)
    r.update(build_model(cases).report(r["A"]))
    r["method"], r["case"], r["seed"] = method, case, seed
    r["history"] = np.asarray(r["history"], dtype=np.float64)
    if "history_solves" in r:
        r["history_solves"] = np.asarray(r["history_solves"], dtype=np.int64)
    print(f"done: {method:10s} {case} seed {seed}  W = {r['weight']:.3f} kg", flush=True)
    return r


def write_tables(results):
    ref = {r["case"]: r["weight"] for r in results if r["method"] == "baseline"}
    ref["ALL"] = next(r["weight"] for r in results
                      if r["method"] == "diff_slsqp" and r["case"] == "ALL")
    cols = ["case", "method", "seed", "weight_kg", "diff_vs_ref_%", "max_violation",
            "max_disp_mm", "max_stress_ratio", "iterations", "fe_solves",
            "time_s", "converged", "pinn_disp_error"]
    rows = []
    for r in results:
        rows.append({
            "case": r["case"], "method": r["method"],
            "seed": r["seed"] if r["method"].startswith("pinn") else "",
            "weight_kg": f"{r['weight']:.3f}",
            "diff_vs_ref_%": f"{100 * (r['weight'] / ref[r['case']] - 1):+.3f}",
            "max_violation": f"{r['max_violation']:.1e}",
            "max_disp_mm": f"{r['max_disp_mm']:.3f}",
            "max_stress_ratio": f"{r['max_stress_ratio']:.3f}",
            "iterations": r["iterations"], "fe_solves": r["fe_solves"],
            "time_s": f"{r['time_s']:.1f}", "converged": r["success"],
            "pinn_disp_error": f"{r['pinn_disp_error']:.1e}" if "pinn_disp_error" in r else "",
        })
    with open(OUT / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    with open(OUT / "areas_mm2.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["member"] + [f"{r['case']}_{r['method']}" + (f"_s{r['seed']}" if r["method"].startswith("pinn") else "")
                                 for r in results])
        for i in range(72):
            w.writerow([i + 1] + [f"{r['A'][i] * 1e6:.2f}" for r in results])
    return rows


def add_polish(results):
    """Polish every PINN design with Diff-FE + SLSQP (exact equilibrium and gradients)."""
    import torch
    torch.set_num_threads(1)
    out = [r for r in results if r["method"] != "pinn_polish"]
    for r in [r for r in out if r["method"] == "pinn"]:
        cases = ["LC1", "LC2", "LC3"] if r["case"] == "ALL" else [r["case"]]
        p = pinn_polish(cases, r["A"])
        p.update(build_model(cases).report(p["A"]))
        p["method"], p["case"], p["seed"] = "pinn_polish", r["case"], r["seed"]
        p["pinn_weight"] = r["weight"]
        p["pinn_time_s"] = r["time_s"]
        p["history"] = np.asarray(p["history"], dtype=np.float64)
        p["history_solves"] = np.asarray(p["history_solves"], dtype=np.int64)
        out.append(p)
        print(f"done: polish     {r['case']} seed {r['seed']}  {r['weight']:.3f} -> {p['weight']:.3f} kg "
              f"({p['fe_solves']} FE analyses, {p['time_s']:.1f} s)", flush=True)
    return out


def main():
    OUT.mkdir(exist_ok=True)
    raw = OUT / "raw_results.pkl"
    if "--plot-only" in sys.argv:
        results = pickle.load(open(raw, "rb"))
    elif "--polish-only" in sys.argv:
        results = add_polish(pickle.load(open(raw, "rb")))
        pickle.dump(results, open(raw, "wb"))
    else:
        methods = ["baseline", "diff_slsqp", "diff_adam"]
        cases = ("LC1", "LC2", "LC3", "ALL")
        jobs = [(m, c, 0) for c in cases for m in methods if not (m == "baseline" and c == "ALL")]
        if "--no-pinn" not in sys.argv:
            jobs = [("pinn", c, s) for c in cases for s in PINN_SEEDS] + jobs
        workers = 1 if "--serial" in sys.argv else 7
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_job, jobs))
        if "--no-pinn" in sys.argv and raw.exists():
            # keep earlier PINN runs so the slow part need not be repeated
            results = [r for r in pickle.load(open(raw, "rb")) if r["method"] == "pinn"] + results
        results = add_polish(results)
        pickle.dump(results, open(raw, "wb"))

    rows = write_tables(results)
    print(f"\nSaved results to {OUT}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
