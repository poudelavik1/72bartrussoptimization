# 72-Bar Space Truss Optimization: SQP vs Differentiable FE vs PINN

This started as a **class mini project**: minimize the weight of a 72-bar steel space truss with the
3D Direct Stiffness Method and Sequential Quadratic Programming (SQP), subject to AISC ASD 1989 stress,
buckling and displacement limits. It was **later extended** to compare that method with
machine-learning-style approaches built in PyTorch: a **differentiable finite element (Diff-FE)** model
and a **physics-informed neural network (PINN)**.

The full write-up is in [Report.pdf](Report.pdf) (source: [Report.docx](Report.docx)).

![PINN used for the design problem](diff_fe/results/figures/pinn_diagram.png)

## The problem

| Item | Value |
|---|---|
| Structure | 4-storey square tower, 3.048 m × 3.048 m, 6.096 m tall; 20 nodes, 72 bars |
| Supports | nodes 5, 10, 15, 20 fully fixed |
| Material | steel, E = 200 GPa, ρ = 7850 kg/m³, F<sub>y</sub> = 400 MPa |
| Design variables | 72 member areas, 500 – 12,903 mm² |
| Objective | minimize weight W = ρ Σ A<sub>e</sub> L<sub>e</sub> |
| Constraints | tension ≤ 0.6 F<sub>y</sub>; compression ≤ AISC ASD column formula (r = 0.4993 A<sup>0.6777</sup>); every displacement ≤ 5 mm |
| Load cases | **Case 1**: 10 kN down at the 4 top nodes · **Case 2**: 5 kN in +X at nodes 1–4, 11–14 · **Case 3**: Cases 1 + 2 |

## Methods compared

| Method | What it does |
|---|---|
| **Current** (`Problem_Call.ipynb`) | SciPy SLSQP; constraint gradients by finite differences (72 extra analyses per gradient) |
| **Diff-FE + SLSQP** | Same SLSQP, same start, bounds and tolerances, but exact gradients from PyTorch autograd |
| **Diff-FE + Adam** | Adam (the usual neural-network optimizer) on an augmented-Lagrangian loss, exact FE solve every step |
| **PINN** | A neural network predicts the displacements; equilibrium K(A)u = F is a penalty in the loss. No linear solver during training. 3 random seeds per case |
| **PINN + SLSQP polish** | Each trained PINN design is the starting point of a short Diff-FE + SLSQP run |

The PyTorch model reproduces the original code to machine precision (displacement error ≤ 2×10⁻¹⁵,
weight error 2×10⁻¹² kg), and its autograd gradients match finite differences to 3×10⁻⁸
(`diff_fe/check_model.py`). Every final design below was re-checked with the exact FE model.

## Results

Optimized weight in kg (difference from the exact optimum):

| Method | Case 1 | Case 2 | Case 3 | All 3 cases together |
|---|---:|---:|---:|---:|
| Current: SLSQP + finite differences | 850.49 | 852.16 | 853.71 | n/a |
| Diff-FE + SLSQP (exact gradients) | **850.49** | **852.16** | **853.71** | **853.71** |
| Diff-FE + Adam | 850.57 (+0.01 %) | 853.65 (+0.17 %) | 856.85 (+0.37 %) | 854.17 (+0.05 %) |
| PINN, best of 3 seeds | 881.95 (+3.7 %) | 864.64 (+1.5 %) | 865.66 (+1.4 %) | 871.72 (+2.1 %) |
| PINN, all 3 seeds | 882 – 889 | 865 – 923 | 866 – 1043 | 872 – 928 |
| **PINN + SLSQP polish** (every seed) | **850.49** | **852.16** | **853.71** | **853.71** |

Cost: structural (FE) analyses and run time (1 CPU thread per run):

| Method | FE analyses (Case 1 / 2 / 3 / All) | Time |
|---|---|---|
| Current: SLSQP + finite differences | 815 / 963 / 1037 / – | 4 – 5 s |
| Diff-FE + SLSQP | **22 / 26 / 28 / 84** | 0.3 – 1.2 s |
| Diff-FE + Adam | 10,041 / 10,041 / 10,041 / 30,123 | ≈ 16 s |
| PINN | 0 (60,000 training steps) | 5.5 – 6 min |
| PINN + polish | 6 / 8–10 / 8–20 / 24–30 (polish only) | training + < 1 s |

![Final weight per method](diff_fe/results/figures/final_weight.png)

![Convergence against FE analyses](diff_fe/results/figures/convergence_comparison.png)

![FE analyses and run time](diff_fe/results/figures/cost_comparison.png)

![PINN training curves](diff_fe/results/figures/pinn_training.png)

### What the comparison shows

- **Exact gradients are the real win.** Diff-FE + SLSQP finds exactly the same optimum as the original
  code with about **37× fewer structural analyses**. The only change is replacing finite differences
  with autograd: one analysis gives all 72 derivatives through the adjoint
  ∂u/∂A<sub>e</sub> = −K⁻¹ K̂<sub>e</sub> u.
- **Adam gets close but not exact** (0.01–0.37 % heavier) and needs about 10,000 analyses: a first-order
  method approaches a constrained optimum slowly.
- **The PINN alone is the weakest.** It designs the truss without solving a single linear system, and its
  displacements are within 1 % of the FE solution, but the best seed is 1.4–3.7 % too heavy, training
  takes minutes, and seeds differ a lot (Case 3: 866–1043 kg).
- **The polish step fixes it.** Starting SLSQP from each PINN design reaches the exact optimum for all 12
  runs in 6–30 FE analyses, fewer than SLSQP from the default start because the PINN start is close.
- **All load cases at once.** The original code gives a separate design per load case. One design for all
  three gives 853.71 kg, the same as Case 3, because Case 3 = Case 1 + Case 2 governs every member.
- **Case 1 is not a real test**: with a 500 mm² minimum area no constraint is active, so the optimum is
  simply every member at the lower bound. In Cases 2 and 3 only members 38 and 44 (compression,
  buckling-governed) grow, to 531 and 560 mm².

### Why the PINN designs are heavier

Case 1 proves it is an optimizer effect, not a structural one: no constraint is active, yet the PINN
stops 3.7–4.5 % above the lower-bound weight.

1. **The design moves only as fast as the network follows.** Each change of area changes K(A); the
   network's displacements fall out of equilibrium and the residual penalty pushes back until it adapts.
2. **Vanishing gradient near the lower bound.** Areas are A = A<sub>min</sub> + (A<sub>max</sub> − A<sub>min</sub>)·sigmoid(z);
   near A<sub>min</sub> the sigmoid is flat, so lightly loaded members get stuck at 580–810 mm².
3. **Approximate displacements leave a safety margin.** Constraints are checked on the network's
   displacements (0.03–1 % error), so the PINN stops at stress ratios ≈ 0.98–0.99, not 1.00.
4. **A growing penalty freezes the design.** As ρ → 10⁴ any area change creates a large residual
   (Case 3, seed 0 froze at 1,043 kg).
5. **Non-convex, random start.** Training the network and design together has many local solutions,
   so the result depends on the seed.

## Repository layout

```
Problem_Call.ipynb        original class-project code (SLSQP + finite differences)
COORD.csv MEMCON.csv      geometry and connectivity
MEMPROP.csv DBDJ.csv      member properties, supports
FBDJ1-3.csv               load cases 1-3
Report.pdf / .docx        full report (class project + extension)
diff_fe/
  truss_torch.py          differentiable truss FE model (PyTorch) and AISC constraints
  baseline.py             runs the notebook's own functions unchanged, for the comparison
  check_model.py          verifies the PyTorch model and gradients against the notebook
  methods.py              Diff-FE + SLSQP, Diff-FE + Adam, PINN, PINN + polish
  run_comparison.py       runs every method on every case -> results/comparison.csv, areas_mm2.csv
  make_figures.py         report figures -> results/figures/
  build_report.py         writes report.md and Report.docx (pandoc)
  style_report.ps1        styles Report.docx in Word and exports Report.pdf
  report_assets/          images reused from the original report
```

## Reproduce

Requires Python 3.12 with `numpy`, `scipy`, `matplotlib` and `torch` (CPU is enough).

```powershell
cd diff_fe
python check_model.py                         # model and gradient check (seconds)
python run_comparison.py                      # everything, about 25 min (mostly the PINN)
python run_comparison.py --no-pinn --serial   # only the FE-based methods, timed one at a time
python run_comparison.py --polish-only        # re-run only the polish step on saved PINN designs
python make_figures.py                        # figures
```

Building the report additionally needs pandoc and Microsoft Word:

```powershell
python diff_fe/build_report.py
powershell -ExecutionPolicy Bypass -File diff_fe/style_report.ps1
```

`run_comparison.py` saves raw results (with convergence histories) to `diff_fe/results/raw_results.pkl`,
which is not committed; run it once before `make_figures.py` or `build_report.py`.

## License

MIT, see [LICENSE](LICENSE).
