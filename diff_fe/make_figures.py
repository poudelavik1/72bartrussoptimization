"""
Report-quality figures from diff_fe/results/raw_results.pkl
(written by run_comparison.py). Output: diff_fe/results/figures/*.png

    python make_figures.py
"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from truss_torch import build_model                  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
FIG = RES / "figures"

# Fixed colour per method (categorical slots 1-4, validated palette) plus a
# marker / line style so no method is identified by colour alone.
STYLE = {
    "baseline":   dict(color="#257de0", marker="o", ls="-",  label="Current: SLSQP + finite differences"),
    "diff_slsqp": dict(color="#f47230", marker="s", ls="--", label="Diff-FE + SLSQP (exact gradients)"),
    "diff_adam":  dict(color="#00b894", marker="^", ls="-.", label="Diff-FE + Adam (augmented Lagrangian)"),
    "pinn":       dict(color="#f2a600", marker="D", ls=":",  label="PINN (no FE solver)"),
    "pinn_polish": dict(color="#ee7fac", marker="P", ls="-", label="PINN + SLSQP polish"),
}
ORDER = ["baseline", "diff_slsqp", "diff_adam", "pinn", "pinn_polish"]
AREA_ORDER = ORDER[:4]   # the polished PINN equals the optimum
CASES = ["LC1", "LC2", "LC3", "ALL"]
CASE_NAME = {"LC1": "Case 1", "LC2": "Case 2", "LC3": "Case 3", "ALL": "All cases together"}
TEXT, GRID = "#191919", "#d9d9d9"

plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 11, "axes.titlesize": 12,
    "axes.labelsize": 11, "legend.fontsize": 9, "axes.edgecolor": "#666666",
    "axes.labelcolor": TEXT, "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "savefig.dpi": 300,
    "savefig.bbox": "tight", "mathtext.fontset": "stix",
})


def load():
    return pickle.load(open(RES / "raw_results.pkl", "rb"))


def pick(results, method, case, best=True):
    rs = [r for r in results if r["method"] == method and r["case"] == case]
    if not rs:
        return None
    feas = [r for r in rs if r["max_violation"] <= 1e-6] or rs
    return min(feas, key=lambda r: r["weight"]) if best else rs


# ---------------------------------------------------------------------------
def fig_convergence(results):
    """Best weight so far vs. exact count of FE analyses (FE-based methods only).
    The polish line starts from the trained PINN design and counts only the polish analyses."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), sharey=True)
    for ax, case in zip(axes.flat, CASES):
        for m in ("baseline", "diff_slsqp", "diff_adam", "pinn_polish"):
            r = pick(results, m, case)
            if r is None:
                continue
            h = np.asarray(r["history"], float)
            if m != "pinn_polish":
                h = np.minimum.accumulate(h)
            x = np.maximum(np.asarray(r["history_solves"], float), 1)
            # extend to the total count (the last constraint/gradient evaluations come after the last weight call)
            x = np.append(x, max(r["fe_solves"], x[-1]))
            h = np.append(h, h[-1])
            st = STYLE[m]
            ax.plot(x, h, color=st["color"], ls=st["ls"], lw=2, label=st["label"], drawstyle="steps-post")
            ax.plot(x[-1], h[-1], marker=st["marker"], color=st["color"], ms=8,
                    mec="white", mew=1.5, ls="none")
            ax.annotate(f"{int(r['fe_solves'])}", (x[-1], h[-1]), textcoords="offset points",
                        xytext=(0, 9), ha="center", fontsize=8.5, color=TEXT)
        if case == "ALL":
            ax.text(0.97, 0.9, "Current code optimizes one load case at a time:\nno result for all cases together",
                    transform=ax.transAxes, fontsize=8.5, color="#444444", ha="right", va="top")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(800, 25000)
        ax.set_yticks([850, 1000, 2000, 5000, 10000, 20000])
        ax.set_yticklabels(["850", "1,000", "2,000", "5,000", "10,000", "20,000"])
        ax.minorticks_off()
        ax.set_title(CASE_NAME[case], color=TEXT)
        ax.set_xlabel("FE analyses performed (log scale)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Best weight so far (kg, log scale)")
    h, l = axes[0, 0].get_legend_handles_labels()
    l = [x + " (from PINN design)" if x == STYLE["pinn_polish"]["label"] else x for x in l]
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "convergence_comparison.png")
    plt.close(fig)


def fig_pinn_training(results):
    """PINN: weight of the design during training, every seed, with the exact optimum."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), sharey=True)
    seed_ls = {0: "-", 1: "--", 2: ":"}
    shades = {0: "#f2a600", 1: "#c27f00", 2: "#7a5300"}
    for ax, case in zip(axes.flat, CASES):
        for r in sorted(pick(results, "pinn", case, best=False), key=lambda r: r["seed"]):
            h = np.asarray(r["history"], float)
            ax.plot(np.arange(1, h.size + 1), h, color=shades[r["seed"]], ls=seed_ls[r["seed"]], lw=1.6,
                    label=f"PINN seed {r['seed']}")
        pol = pick(results, "pinn_polish", case, best=False)
        if pol:
            ax.plot([1.1e5] * len(pol), [p["weight"] for p in pol], ls="none", marker="P", ms=9,
                    color=STYLE["pinn_polish"]["color"], mec="white", mew=1, zorder=5,
                    label="After SLSQP polish (all seeds)")
        opt = pick(results, "diff_slsqp", case)["weight"]
        ax.axhline(opt, color="#257de0", lw=1.4, ls="-.", label="Exact optimum (Diff-FE + SLSQP)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(800, 25000)
        ax.set_yticks([850, 1000, 2000, 5000, 10000, 20000])
        ax.set_yticklabels(["850", "1,000", "2,000", "5,000", "10,000", "20,000"])
        ax.minorticks_off()
        ax.set_xlim(1, 1.6e5)
        ax.set_title(CASE_NAME[case], color=TEXT)
        ax.set_xlabel("Training steps (log scale)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Design weight (kg, log scale)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=8.5,
               columnspacing=1.2, handlelength=2.2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "pinn_training.png")
    plt.close(fig)


def fig_weight(results):
    """Final weight per case and method; PINN seeds shown as individual points."""
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    w = 0.16
    for k, m in enumerate(ORDER):
        xs, ys = [], []
        for i, case in enumerate(CASES):
            r = pick(results, m, case)
            if r is None:
                continue
            x = i + (k - 2) * w
            xs.append(x)
            ys.append(r["weight"])
            if m == "pinn":
                for rr in pick(results, m, case, best=False):
                    ax.plot(x, rr["weight"], marker="D", ms=5.5, color="#7a5300",
                            mfc="white", mew=1.4, ls="none", zorder=5)
        ax.bar(xs, ys, width=w - 0.03, color=STYLE[m]["color"], label=STYLE[m]["label"],
                      edgecolor="white", linewidth=1.0, zorder=3)
    for i, case in enumerate(CASES):
        ref = pick(results, "diff_slsqp", case)["weight"]
        ax.hlines(ref, i - 2.5 * w, i + 2.5 * w, colors=TEXT, lw=1.1, ls="--", zorder=4)
        ax.text(i, 1003, f"optimum\n{ref:.2f} kg", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.text(3 - 2 * w, 846, "n/a", ha="center", va="bottom", fontsize=8, color="#444444")
    ax.plot([], [], marker="D", ms=5.5, color="#7a5300", mfc="white", mew=1.4, ls="none",
            label="PINN, each random seed")
    ax.plot([], [], color=TEXT, lw=1.1, ls="--", label="Exact optimum")
    ax.set_xticks(range(len(CASES)), [CASE_NAME[c] for c in CASES])
    ax.set_ylabel("Optimized weight (kg)")
    ax.set_ylim(840, 1060)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", frameon=False, ncol=4, bbox_to_anchor=(0.5, -0.09), fontsize=8.5,
              columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(FIG / "final_weight.png")
    plt.close(fig)


def fig_cost(results):
    """Two separate charts (no dual axis): FE analyses and run time."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    panels = (
        (axes[0], ["baseline", "diff_slsqp", "diff_adam", "pinn_polish"], "FE analyses (log scale)"),
        (axes[1], ["baseline", "diff_slsqp", "diff_adam", "pinn", "pinn_polish"], "Run time, s (log scale)"),
    )
    for ax, meths, ylabel in panels:
        n = len(meths)
        for k, m in enumerate(meths):
            xs, ys = [], []
            for i, case in enumerate(CASES):
                r = pick(results, m, case)
                if r is None:
                    continue
                xs.append(i + (k - (n - 1) / 2) * (0.84 / n))
                if ax is axes[0]:
                    ys.append(r["fe_solves"])
                elif m == "pinn_polish":
                    ys.append(r["pinn_time_s"] + r["time_s"])      # training + polish
                else:
                    ys.append(r["time_s"])
            bars = ax.bar(xs, ys, width=0.84 / n - 0.02, color=STYLE[m]["color"],
                          label=STYLE[m]["label"], edgecolor="white", linewidth=1.0, zorder=3)
            if ax is axes[0]:
                for b, y in zip(bars, ys):
                    ax.text(b.get_x() + b.get_width() / 2, y * 1.15, f"{int(y)}",
                            ha="center", va="bottom", fontsize=7.5, color=TEXT)
        ax.set_yscale("log")
        x_na = 3 + (0 - (n - 1) / 2) * (0.84 / n)
        ax.text(x_na, 1.15 * (6 if ax is axes[0] else 0.2), "n/a", ha="center", fontsize=8, color="#444444")
        ax.set_xticks(range(len(CASES)), [CASE_NAME[c].replace(" together", "") for c in CASES])
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
    axes[0].set_title("Structural analyses needed\n(PINN + polish: polish step only)", color=TEXT, fontsize=11)
    axes[1].set_title("Wall-clock time, 1 CPU thread per job\n(PINN + polish: training + polish)", color=TEXT, fontsize=11)
    axes[0].set_ylim(5, 40000)
    axes[1].set_ylim(0.2, 2000)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIG / "cost_comparison.png")
    plt.close(fig)


def fig_areas(results, case="LC3"):
    """Member areas: only the members that differ between methods are interesting."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    rs = {m: pick(results, m, case) for m in AREA_ORDER}
    members = np.arange(1, 73)
    for m in AREA_ORDER:
        st = STYLE[m]
        ax.plot(members, rs[m]["A"] * 1e6, ls="none", marker=st["marker"], ms=7 if m != "pinn" else 5,
                mfc=st["color"] if m in ("baseline", "pinn") else "none", mec=st["color"],
                mew=1.5, label=st["label"], zorder=3)
    ax.axhline(500, color="#666666", lw=1, ls="--", zorder=2)
    ax.text(72.5, 505, "lower bound 500 mm²", ha="right", va="bottom", fontsize=8.5, color="#444444")
    ax.set_xlabel("Member number")
    ax.set_ylabel("Area (mm²)")
    ax.set_xlim(0, 73)
    ax.set_title(f"Optimized member areas - {CASE_NAME[case]}", color=TEXT)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(FIG / f"areas_{case}.png")
    plt.close(fig)


def fig_shape(results, case):
    """Undeformed (grey) and deformed (coloured by stress ratio) shape at the optimum."""
    r = pick(results, "diff_slsqp", case)
    m = build_model([case])
    A = torch.tensor(r["A"])
    with torch.no_grad():
        U = torch.linalg.solve(m.stiffness(A), m.F)[:, 0].numpy()
    Ufull = np.zeros(3 * m.nj)
    Ufull[m.free] = U
    Ufull = Ufull.reshape(-1, 3)
    sr = r["stress_ratio"]
    umax = np.abs(Ufull).max()
    scale = 0.12 * np.ptp(m.coord, axis=0).max() / max(np.linalg.norm(Ufull, axis=1).max(), 1e-12)
    D = m.coord + scale * Ufull

    cmap = LinearSegmentedColormap.from_list("sr", ["#cfe3f9", "#257de0", "#0d3f7a"])
    norm = Normalize(0, 1)
    fig = plt.figure(figsize=(5.4, 5.6))
    ax = fig.add_subplot(111, projection="3d")
    for e, (a, b) in enumerate(m.memcon):
        ax.plot(*m.coord[[a, b]].T, color="#b5b5b5", lw=0.8, ls="--")
        ax.plot(*D[[a, b]].T, color=cmap(norm(sr[e])), lw=1.2 + 2.5 * (r["A"][e] - 5e-4) / 1e-4 * 0.1)
    sup = np.isclose(m.coord[:, 2], 0)
    ax.scatter(*m.coord[sup].T, marker="^", s=50, color="#191919", depthshade=False)
    ax.scatter(*D[~sup].T, s=10, color="#191919", depthshade=False)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_box_aspect((1, 1, 2))
    ax.view_init(elev=18, azim=-60)
    ax.set_title(f"{CASE_NAME[case]}: deformed shape ×{scale:.0f}\n"
                 f"max displacement {umax * 1e3:.2f} mm, max stress ratio {sr.max():.2f}",
                 fontsize=10.5, color=TEXT)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.55, pad=0.1)
    cb.set_label(r"Stress ratio $|\sigma| / \sigma_{allow}$")
    ax.xaxis.labelpad = 8
    ax.yaxis.labelpad = 8
    fig.savefig(FIG / f"shape_{case}.png", bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)


def fig_convergence_case(results, case):
    """Per-case convergence of the current method, in the original report's style."""
    r = pick(results, "baseline", case)
    h = np.asarray(r["history"], float)
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    x = np.arange(1, h.size + 1)
    ax.plot(x, h, ls="none", marker="o", ms=3.5, color="#257de0", alpha=0.45, label="Raw evaluations")
    ax.plot(x, np.minimum.accumulate(h), color="#f47230", lw=2, label="Best weight so far")
    ax.set_xlabel("Function evaluations")
    ax.set_ylabel("Total weight of structure (kg)")
    ax.set_title(f"{CASE_NAME[case]}: convergence of weight (SLSQP)", color=TEXT)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / f"convergence_{case}.png")
    plt.close(fig)


def fig_pinn_diagram():
    """Schematic of the PINN used for the design problem."""
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.set_xlim(-0.1, 10.1)
    ax.set_ylim(-0.8, 4.95)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    fc=fc, ec="#444444", lw=1.2))
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=10.5,
                fontweight="bold", color=TEXT)
        ax.text(x + w / 2, y + h / 2 - 0.15, body, ha="center", va="center", fontsize=9.5, color=TEXT)

    def arrow(x0, y0, x1, y1, color="#444444", ls="-"):
        ax.annotate("", (x1, y1), (x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, ls=ls, shrinkA=0, shrinkB=0))

    # top row: analysis by the network
    box(0.0, 2.75, 2.0, 1.5, "Input", "node coordinates\n$(x, y, z)$\n+ load-case id", "#eef4fc")
    box(2.6, 2.75, 2.0, 1.5, "Neural network", "3 hidden layers\n64 neurons, tanh", "#cfe3f9")
    box(5.2, 2.75, 2.0, 1.5, "Displacements", "$u_{NN}$ at every node\n(supports set to 0)", "#eef4fc")
    # bottom row: design
    box(0.0, 0.35, 2.0, 1.5, "Design variables", "$A = A_{min} + (A_{max}-A_{min})$\n$\\cdot\\,\\mathrm{sigmoid}(z)$", "#fde3d3")
    box(5.2, 0.35, 2.0, 1.5, "Stiffness", "$K(A) = \\sum_e A_e \\hat{K}_e$", "#fde3d3")
    # loss
    box(7.75, 0.35, 2.25, 3.9, "Loss",
        "$W(A)\\,/\\,W_0$\nweight\n\n$+\\ \\mathrm{AL}[\\,g(A, u_{NN}) \\leq 0\\,]$\nstress, buckling,\ndisplacement\n\n"
        "$+\\ \\mu^T r + \\frac{\\rho}{2}\\,\\|r\\|^2$\nequilibrium\n\n$r = (K u_{NN} - F)/F_{max}$", "#fff4d6")

    # forward pass (solid grey): every arrow runs left to right, none cross
    arrow(2.0, 3.5, 2.6, 3.5)
    arrow(4.6, 3.5, 5.2, 3.5)
    arrow(7.2, 3.5, 7.75, 3.5)
    ax.text(7.47, 3.62, "$u_{NN}$", ha="center", va="bottom", fontsize=9.5, color=TEXT)
    arrow(2.0, 1.1, 5.2, 1.1)
    ax.text(3.6, 1.22, "$A$", ha="center", va="bottom", fontsize=9.5, color=TEXT)
    arrow(7.2, 1.1, 7.75, 1.1)
    ax.text(7.47, 1.22, "$K(A)$", ha="center", va="bottom", fontsize=9.5, color=TEXT)

    # backward pass (dashed blue): one route above the boxes, one below
    blue = "#257de0"
    ax.plot([8.875, 8.875, 3.6, 3.6], [4.25, 4.6, 4.6, 4.33], color=blue, lw=1.4, ls="--")
    arrow(3.6, 4.36, 3.6, 4.25, color=blue)
    ax.text(6.25, 4.66, r"Adam step on network weights $\theta$ using $\partial\mathcal{L}/\partial\theta$",
            ha="center", va="bottom", fontsize=9.5, color=blue)
    ax.plot([8.875, 8.875, 1.0, 1.0], [0.35, -0.05, -0.05, 0.27], color=blue, lw=1.4, ls="--")
    arrow(1.0, 0.24, 1.0, 0.35, color=blue)
    ax.text(4.9, -0.11, r"Adam step on area variables $z$ using $\partial\mathcal{L}/\partial z$",
            ha="center", va="top", fontsize=9.5, color=blue)
    ax.text(5.0, -0.62, r"Every 500 steps the multipliers $\lambda, \mu$ are updated and the penalty $\rho$ "
            "is doubled.  No linear system is solved during training.",
            ha="center", va="center", fontsize=9, color="#444444")
    fig.savefig(FIG / "pinn_diagram.png")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    results = load()
    fig_convergence(results)
    fig_pinn_training(results)
    fig_weight(results)
    fig_cost(results)
    fig_areas(results, "LC3")
    for c in ("LC1", "LC2", "LC3"):
        fig_shape(results, c)
        fig_convergence_case(results, c)
    fig_pinn_diagram()
    print("Figures written to", FIG)


if __name__ == "__main__":
    main()
