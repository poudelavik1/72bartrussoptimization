---
title: "Weight Optimization of a 72-Bar Space Truss: SQP, Differentiable FE and PINN"
author: "Avik Poudel"
---

# INTRODUCTION

This work started as a **class mini project**: a comprehensive structural analysis and weight optimization of a 72-bar space truss using the 3D Direct Stiffness Method. The analysis code was modified to suit a space truss, the specified loading conditions and material properties were applied, and compliance with AISC ASD 1989 (stress, buckling and displacement limits) was assessed. The member areas were optimized with Sequential Quadratic Programming (SQP).

The project was **later extended** to compare the original method with two newer, machine-learning-style approaches: a **differentiable finite element (Diff-FE)** model written in PyTorch, and a **physics-informed neural network (PINN)** that replaces the finite element solver with a neural network trained on the equilibrium equations. Sections 1 to 4 describe the original class project; the extension is described from the section *Extension: Differentiable FE and PINN* onward.

| ![](diff_fe/report_assets/blender_model.png){width=2.9in} | ![](diff_fe/report_assets/truss_model.png){width=2.9in} |
|:---:|:---:|
| **3D blender Model** | **Model** |

# METHODOLOGY

## MODIFICATION OF 3D STIFFNESS MATRIX

The available code was written for a 3D space frame, so it was converted to handle a 3D space truss by reducing the 12 × 12 member stiffness matrix to a 6 × 6 matrix. This is achieved by setting the bending and torsion terms ($I_y$, $I_z$ and $J$) to zero, which leaves only the axial terms:

$$K' = \frac{EA}{L}\begin{bmatrix} 1 & 0 & 0 & -1 & 0 & 0 \\ 0 & 0 & 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 & 0 & 0 \\ -1 & 0 & 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 & 0 & 0 \end{bmatrix}$$

The member is oriented with the nodal coordinates $(x_j, y_j, z_j)$ and $(x_k, y_k, z_k)$, giving the direction cosines

$$C_x = \frac{x_k - x_j}{L},\quad C_y = \frac{y_k - y_j}{L},\quad C_z = \frac{z_k - z_j}{L},\qquad L = \sqrt{(x_k-x_j)^2 + (y_k-y_j)^2 + (z_k-z_j)^2}$$

and the global member stiffness matrix

$$K_G = \frac{EA}{L}\begin{bmatrix} \mathbf{c}\mathbf{c}^T & -\mathbf{c}\mathbf{c}^T \\ -\mathbf{c}\mathbf{c}^T & \mathbf{c}\mathbf{c}^T \end{bmatrix},\qquad \mathbf{c} = [C_x\; C_y\; C_z]^T$$

$K_G$ is the transformed stiffness matrix. The member matrices are assembled into the global stiffness matrix $K$, the supports (nodes 5, 10, 15 and 20, fully fixed) are removed, and $K\,u = F$ is solved for the nodal displacements. The axial force in each member is $N = \frac{EA}{L}\,\mathbf{c}^T(u_k - u_j)$ and the stress is $\sigma = N/A$.

## OPTIMIZATION METHODOLOGY

The goal of this mini project was to reduce the overall weight of a three-dimensional space truss consisting of 72 bars while making certain that all structural performance constraints regarding stress and deformation are met. This section details the optimization approach: the mathematical formulation, analysis process, and the Sequential Quadratic Programming (SQP) algorithm.

1. **Design Variables:** the cross-section areas of the truss members are the design variables,
   $$x = [A_1, A_2, \ldots, A_{NE}]^T,\qquad A_{min} = 500\ \text{mm}^2 \le A_e \le A_{max} = 12903\ \text{mm}^2$$
2. **Objective function, weight minimization:**
   $$W(x) = \rho \sum_{e=1}^{NE} A_e L_e,\qquad \rho = 7850\ \text{kg/m}^3$$
3. **Constraint formulation:** two kinds of constraint keep the optimized structure safe:
    - *Stress constraints:* the axial stress in each member must not exceed the allowable stress. Members in tension are limited to $0.6F_y$ ($F_y$ = 400 MPa). Members in compression are limited by the AISC ASD 1989 column formula, with slenderness $\lambda = L/r$, $C_c = \sqrt{2\pi^2E/F_y}$ and radius of gyration estimated as $r = 0.4993\,A^{0.6777}$ (cm, cm²):
      $$\sigma_{allow} = \frac{\left(1-\frac{\lambda^2}{2C_c^2}\right)F_y}{\frac{5}{3}+\frac{3\lambda}{8C_c}-\frac{\lambda^3}{8C_c^3}}\ \ (\lambda < C_c),\qquad \sigma_{allow} = \frac{12\pi^2E}{23\lambda^2}\ \ (\lambda \ge C_c)$$
    - *Displacement constraints:* critical nodal displacements must remain below 5 mm.
4. **Sequential Quadratic Programming (SQP) algorithm:** SQP solves the nonlinear constrained problem through a sequence of Quadratic Programming (QP) subproblems. Each iteration consists of:
    - *Linearization of constraints* about the current design point.
    - *Quadratic model of the Lagrangian*, where $H_k$ is the approximation of the Hessian.
    - *Solving the QP subproblem* to obtain the search direction $d_k$.
    - *Evaluation and constraint checking:* the updated design is analyzed to compute new structural responses.
    - *Convergence check:* if not converged, the next iteration begins.

In the original code (SciPy SLSQP) the gradients of the constraints are obtained by **finite differences**: every gradient needs one extra structural analysis per design variable, i.e. 72 extra analyses.

![Flowchart of the SQP optimization (class project).](diff_fe/report_assets/flowchart.png){width=4.6in}

# RESULTS

Three load cases were analyzed: **Case 1**, 10 kN downward at the four top nodes; **Case 2**, 5 kN in +X at nodes 1–4 and 11–14; **Case 3**, Cases 1 and 2 together.

**Case 1.**

| ![](diff_fe/results/figures/shape_LC1.png){width=2.9in} | ![](diff_fe/results/figures/convergence_LC1.png){width=2.9in} |
|:---:|:---:|
| Fig. Deformed shape of optimized area | Fig. Convergence plot of the optimized weight |

**Case 2.**

| ![](diff_fe/results/figures/shape_LC2.png){width=2.9in} | ![](diff_fe/results/figures/convergence_LC2.png){width=2.9in} |
|:---:|:---:|
| Fig. Deformed shape of optimized area | Fig. Convergence plot of the optimized weight |

**Case 3.**

| ![](diff_fe/results/figures/shape_LC3.png){width=2.9in} | ![](diff_fe/results/figures/convergence_LC3.png){width=2.9in} |
|:---:|:---:|
| Fig. Deformed shape of optimized area | Fig. Convergence plot of the optimized weight |

**Member results (SQP, original method).** SR = stress ratio $|\sigma|/\sigma_{allow}$.

| Member | C1 Area (mm²) | C1 Weight (kg) | C1 SR | C2 Area (mm²) | C2 Weight (kg) | C2 SR | C3 Area (mm²) | C3 Weight (kg) | C3 SR | Check |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 500.0 | 5.982 | 0.172 | 500.0 | 5.982 | 0.159 | 500.0 | 5.982 | 0.086 | OK |
| 2 | 500.0 | 11.963 | 0.009 | 500.0 | 11.963 | 0.067 | 500.0 | 11.963 | 0.002 | OK |
| 3 | 500.0 | 13.375 | 0.126 | 500.0 | 13.375 | 0.022 | 500.0 | 13.375 | 0.012 | OK |
| 4 | 500.0 | 16.919 | 0.010 | 500.0 | 16.919 | 0.066 | 500.0 | 16.919 | 0.007 | OK |
| 5 | 500.0 | 5.982 | 0.177 | 500.0 | 5.982 | 0.042 | 500.0 | 5.982 | 0.079 | OK |
| 6 | 500.0 | 11.963 | 0.005 | 500.0 | 11.963 | 0.002 | 500.0 | 11.963 | 0.007 | OK |
| 7 | 500.0 | 11.963 | 0.005 | 500.0 | 11.963 | 0.106 | 500.0 | 11.963 | 0.060 | OK |
| 8 | 500.0 | 11.963 | 0.009 | 500.0 | 11.963 | 0.004 | 500.0 | 11.963 | 0.013 | OK |
| 9 | 500.0 | 5.982 | 0.177 | 500.0 | 5.982 | 0.089 | 500.0 | 5.982 | 0.266 | OK |
| 10 | 500.0 | 11.963 | 0.008 | 500.0 | 11.963 | 0.074 | 500.0 | 11.963 | 0.000 | OK |
| 11 | 500.0 | 13.375 | 0.126 | 500.0 | 13.375 | 0.088 | 500.0 | 13.375 | 0.074 | OK |
| 12 | 500.0 | 13.375 | 0.093 | 500.0 | 13.375 | 0.006 | 500.0 | 13.375 | 0.018 | OK |
| 13 | 500.0 | 13.375 | 0.126 | 500.0 | 13.375 | 0.244 | 500.0 | 13.375 | 0.369 | OK |
| 14 | 500.0 | 5.982 | 0.172 | 500.0 | 5.982 | 0.361 | 500.0 | 5.982 | 0.531 | OK |
| 15 | 500.0 | 16.919 | 0.008 | 500.0 | 16.919 | 0.067 | 500.0 | 16.919 | 0.005 | OK |
| 16 | 500.0 | 11.963 | 0.010 | 500.0 | 11.963 | 0.218 | 500.0 | 11.963 | 0.130 | OK |
| 17 | 500.0 | 11.963 | 0.010 | 500.0 | 11.963 | 0.074 | 500.0 | 11.963 | 0.003 | OK |
| 18 | 500.0 | 5.982 | 0.178 | 500.0 | 5.982 | 0.094 | 500.0 | 5.982 | 0.017 | OK |
| 19 | 500.0 | 5.982 | 0.178 | 500.0 | 5.982 | 0.208 | 500.0 | 5.982 | 0.386 | OK |
| 20 | 500.0 | 13.375 | 0.093 | 500.0 | 13.375 | 0.050 | 500.0 | 13.375 | 0.144 | OK |
| 21 | 500.0 | 13.375 | 0.093 | 500.0 | 13.375 | 0.885 | 500.0 | 13.375 | 0.973 | OK |
| 22 | 500.0 | 13.375 | 0.126 | 500.0 | 13.375 | 0.022 | 500.0 | 13.375 | 0.012 | OK |
| 23 | 500.0 | 11.963 | 0.008 | 500.0 | 11.963 | 0.009 | 500.0 | 11.963 | 0.017 | OK |
| 24 | 500.0 | 11.963 | 0.010 | 500.0 | 11.963 | 0.025 | 500.0 | 11.963 | 0.035 | OK |
| 25 | 500.0 | 5.982 | 0.178 | 500.0 | 5.982 | 0.208 | 500.0 | 5.982 | 0.386 | OK |
| 26 | 500.0 | 16.919 | 0.009 | 500.0 | 16.919 | 0.064 | 500.0 | 16.919 | 0.006 | OK |
| 27 | 500.0 | 5.982 | 0.172 | 500.0 | 5.982 | 0.159 | 500.0 | 5.982 | 0.086 | OK |
| 28 | 500.0 | 5.982 | 0.172 | 500.0 | 5.982 | 0.361 | 500.0 | 5.982 | 0.531 | OK |
| 29 | 500.0 | 13.375 | 0.093 | 500.0 | 13.375 | 0.885 | 500.0 | 13.375 | 0.973 | OK |
| 30 | 500.0 | 13.375 | 0.126 | 500.0 | 13.375 | 0.244 | 500.0 | 13.375 | 0.369 | OK |
| 31 | 500.0 | 13.375 | 0.093 | 500.0 | 13.375 | 0.006 | 500.0 | 13.375 | 0.018 | OK |
| 32 | 500.0 | 13.375 | 0.093 | 500.0 | 13.375 | 0.050 | 500.0 | 13.375 | 0.144 | OK |
| 33 | 500.0 | 13.375 | 0.095 | 500.0 | 13.375 | 0.004 | 500.0 | 13.375 | 0.044 | OK |
| 34 | 500.0 | 11.963 | 0.008 | 500.0 | 11.963 | 0.074 | 500.0 | 11.963 | 0.000 | OK |
| 35 | 500.0 | 13.375 | 0.093 | 500.0 | 13.375 | 0.064 | 500.0 | 13.375 | 0.056 | OK |
| 36 | 500.0 | 5.982 | 0.178 | 500.0 | 5.982 | 0.094 | 500.0 | 5.982 | 0.017 | OK |
| 37 | 500.0 | 13.375 | 0.095 | 500.0 | 13.375 | 0.609 | 500.0 | 13.375 | 0.706 | OK |
| 38 | 500.0 | 13.375 | 0.126 | 531.2 | 14.210 | 1.000 | 560.2 | 14.985 | 1.000 | OK |
| 39 | 500.0 | 11.963 | 0.008 | 500.0 | 11.963 | 0.067 | 500.0 | 11.963 | 0.001 | OK |
| 40 | 500.0 | 13.375 | 0.126 | 500.0 | 13.375 | 0.088 | 500.0 | 13.375 | 0.074 | OK |
| 41 | 500.0 | 16.919 | 0.008 | 500.0 | 16.919 | 0.067 | 500.0 | 16.919 | 0.005 | OK |
| 42 | 500.0 | 16.919 | 0.010 | 500.0 | 16.919 | 0.066 | 500.0 | 16.919 | 0.007 | OK |
| 43 | 500.0 | 13.375 | 0.093 | 500.0 | 13.375 | 0.064 | 500.0 | 13.375 | 0.056 | OK |
| 44 | 500.0 | 13.375 | 0.126 | 531.2 | 14.210 | 1.000 | 560.2 | 14.985 | 1.000 | OK |
| 45 | 500.0 | 11.963 | 0.010 | 500.0 | 11.963 | 0.074 | 500.0 | 11.963 | 0.003 | OK |
| 46 | 500.0 | 13.375 | 0.095 | 500.0 | 13.375 | 0.030 | 500.0 | 13.375 | 0.125 | OK |
| 47 | 500.0 | 5.982 | 0.177 | 500.0 | 5.982 | 0.089 | 500.0 | 5.982 | 0.266 | OK |
| 48 | 500.0 | 13.375 | 0.095 | 500.0 | 13.375 | 0.609 | 500.0 | 13.375 | 0.706 | OK |
| 49 | 500.0 | 13.375 | 0.095 | 500.0 | 13.375 | 0.004 | 500.0 | 13.375 | 0.044 | OK |
| 50 | 500.0 | 13.375 | 0.095 | 500.0 | 13.375 | 0.030 | 500.0 | 13.375 | 0.125 | OK |
| 51 | 500.0 | 11.963 | 0.009 | 500.0 | 11.963 | 0.067 | 500.0 | 11.963 | 0.002 | OK |
| 52 | 500.0 | 13.375 | 0.095 | 500.0 | 13.375 | 0.041 | 500.0 | 13.375 | 0.033 | OK |
| 53 | 500.0 | 5.982 | 0.177 | 500.0 | 5.982 | 0.042 | 500.0 | 5.982 | 0.079 | OK |
| 54 | 500.0 | 11.963 | 0.009 | 500.0 | 11.963 | 0.029 | 500.0 | 11.963 | 0.006 | OK |
| 55 | 500.0 | 16.919 | 0.009 | 500.0 | 16.919 | 0.064 | 500.0 | 16.919 | 0.006 | OK |
| 56 | 500.0 | 13.375 | 0.095 | 500.0 | 13.375 | 0.041 | 500.0 | 13.375 | 0.033 | OK |
| 57 | 500.0 | 5.982 | 0.175 | 500.0 | 5.982 | 0.013 | 500.0 | 5.982 | 0.145 | OK |
| 58 | 500.0 | 5.982 | 0.175 | 500.0 | 5.982 | 0.018 | 500.0 | 5.982 | 0.193 | OK |
| 59 | 500.0 | 16.919 | 0.005 | 500.0 | 16.919 | 0.087 | 500.0 | 16.919 | 0.000 | OK |
| 60 | 500.0 | 13.375 | 0.109 | 500.0 | 13.375 | 0.002 | 500.0 | 13.375 | 0.087 | OK |
| 61 | 500.0 | 13.375 | 0.109 | 500.0 | 13.375 | 0.353 | 500.0 | 13.375 | 0.462 | OK |
| 62 | 500.0 | 13.375 | 0.109 | 500.0 | 13.375 | 0.001 | 500.0 | 13.375 | 0.098 | OK |
| 63 | 500.0 | 5.982 | 0.175 | 500.0 | 5.982 | 0.018 | 500.0 | 5.982 | 0.193 | OK |
| 64 | 500.0 | 13.375 | 0.109 | 500.0 | 13.375 | 0.353 | 500.0 | 13.375 | 0.462 | OK |
| 65 | 500.0 | 13.375 | 0.109 | 500.0 | 13.375 | 0.002 | 500.0 | 13.375 | 0.087 | OK |
| 66 | 500.0 | 13.375 | 0.109 | 500.0 | 13.375 | 0.001 | 500.0 | 13.375 | 0.098 | OK |
| 67 | 500.0 | 11.963 | 0.005 | 500.0 | 11.963 | 0.106 | 500.0 | 11.963 | 0.060 | OK |
| 68 | 500.0 | 13.375 | 0.109 | 500.0 | 13.375 | 0.016 | 500.0 | 13.375 | 0.007 | OK |
| 69 | 500.0 | 5.982 | 0.175 | 500.0 | 5.982 | 0.013 | 500.0 | 5.982 | 0.145 | OK |
| 70 | 500.0 | 11.963 | 0.005 | 500.0 | 11.963 | 0.002 | 500.0 | 11.963 | 0.007 | OK |
| 71 | 500.0 | 16.919 | 0.005 | 500.0 | 16.919 | 0.087 | 500.0 | 16.919 | 0.000 | OK |
| 72 | 500.0 | 13.375 | 0.109 | 500.0 | 13.375 | 0.016 | 500.0 | 13.375 | 0.007 | OK |
| **Total** | | **850.49** | | | **852.16** | | | **853.71** | | |

**Maximum nodal displacement at the optimum.**

| Node | Case 1 max \|u\| (mm) | Case 2 max \|u\| (mm) | Case 3 max \|u\| (mm) | Limit (mm) | Check |
|---:|---:|---:|---:|---:|:---:|
| 1 | 0.550 | 2.614 | 2.591 | 5.000 | OK |
| 2 | 0.413 | 1.963 | 1.932 | 5.000 | OK |
| 3 | 0.274 | 1.261 | 1.232 | 5.000 | OK |
| 4 | 0.135 | 0.571 | 0.536 | 5.000 | OK |
| 5 | 0.000 | 0.000 | 0.000 | 5.000 | OK |
| 6 | 0.550 | 2.573 | 2.567 | 5.000 | OK |
| 7 | 0.413 | 1.937 | 1.940 | 5.000 | OK |
| 8 | 0.274 | 1.232 | 1.232 | 5.000 | OK |
| 9 | 0.135 | 0.542 | 0.548 | 5.000 | OK |
| 10 | 0.000 | 0.000 | 0.000 | 5.000 | OK |
| 11 | 0.550 | 2.614 | 2.591 | 5.000 | OK |
| 12 | 0.413 | 1.963 | 1.932 | 5.000 | OK |
| 13 | 0.274 | 1.261 | 1.232 | 5.000 | OK |
| 14 | 0.135 | 0.571 | 0.536 | 5.000 | OK |
| 15 | 0.000 | 0.000 | 0.000 | 5.000 | OK |
| 16 | 0.550 | 2.573 | 2.567 | 5.000 | OK |
| 17 | 0.413 | 1.937 | 1.940 | 5.000 | OK |
| 18 | 0.274 | 1.232 | 1.232 | 5.000 | OK |
| 19 | 0.135 | 0.542 | 0.548 | 5.000 | OK |
| 20 | 0.000 | 0.000 | 0.000 | 5.000 | OK |

**The weight of the truss for Cases 1, 2 and 3 was found to be 850.49 kg, 852.16 kg and 853.71 kg.**

In Case 1 every member stays at the 500 mm² lower bound: with all areas at the minimum the largest stress ratio is only 0.18 and the largest displacement 0.55 mm, so no constraint is active and the optimum is the lower-bound weight. In Cases 2 and 3 the lateral load makes two compression members (38 and 44) governed by buckling; they increase to 560.2 mm² in Case 3 with a stress ratio of exactly 1.0, and all other members stay at the lower bound.

## Compliance check with AISC ASD 1989

All optimized members were checked for axial stress, buckling and displacement limits according to AISC ASD 1989. For each member the axial stress was compared with the allowable stress, and the stress ratio

$$SR = \frac{|\sigma|}{\sigma_{allow}}$$

was computed. All members have $SR \le 1.0$ and all nodal displacements are below 5 mm, so the design satisfies the allowable stress and displacement requirements.

# EXTENSION: DIFFERENTIABLE FE AND PINN

After the class project the work was extended to answer one question: *can machine-learning tools make this optimization faster or better?* Three new methods were implemented in PyTorch (folder `diff_fe/`) and compared with the original SQP code on exactly the same problem.

## Differentiable finite element model

The stiffness matrix of a truss is **linear in the member areas**, so it can be written once as

$$K(A) = \sum_{e=1}^{72} A_e\,\hat K_e,\qquad \hat K_e = \frac{E}{L_e}\begin{bmatrix} \mathbf{c}\mathbf{c}^T & -\mathbf{c}\mathbf{c}^T \\ -\mathbf{c}\mathbf{c}^T & \mathbf{c}\mathbf{c}^T \end{bmatrix}$$

where the unit matrices $\hat K_e$ are computed once. The stress in a member does not depend on its area once $u$ is known: $\sigma = B\,u$ with $B_e = \frac{E}{L_e}[-\mathbf{c}^T\ \ \mathbf{c}^T]$. Every step (assembly, solve, stresses, AISC allowable, constraints) is written in PyTorch, so **automatic differentiation** returns the exact gradient of every constraint with respect to all 72 areas. Mathematically this is the adjoint sensitivity

$$\frac{\partial u}{\partial A_e} = -K^{-1}\hat K_e\,u$$

which reuses the same stiffness matrix, so one analysis gives all 72 derivatives instead of 72 extra analyses.

The constraints were also written in a smooth but equivalent form: $+u/u_{lim}-1 \le 0$ and $-u/u_{lim}-1 \le 0$ for every free degree of freedom, $\sigma/0.6F_y - 1 \le 0$ for tension and $-\sigma/\sigma_c(A) - 1 \le 0$ for compression. This feasible set is exactly the original one ($\max|u| \le 5$ mm and $SR \le 1$), but without the max() and absolute value that make gradients jump.

**Verification.** For random areas the PyTorch model reproduces the original code to machine precision (relative displacement error $\le 2\times10^{-15}$, stress-ratio error $\le 10^{-16}$, weight error $2\times10^{-12}$ kg) in all three cases, and the autograd gradients of all 240 constraints match central finite differences to a relative error of $3\times10^{-8}$.

## Methods compared

1. **Current method:** the original code, unchanged (SciPy SLSQP, gradients by finite differences).
2. **Diff-FE + SLSQP:** the same SLSQP algorithm, same starting point, bounds and tolerances, but given the exact autograd gradients.
3. **Diff-FE + Adam:** the Adam optimizer used to train neural networks, applied to an augmented-Lagrangian loss with an exact FE solve in every step (40 × 250 steps). Areas are kept inside the bounds by $A = A_{min} + (A_{max}-A_{min})\,\text{sigmoid}(z)$.
4. **PINN:** no linear solver is used during training. A neural network predicts the displacements and equilibrium is imposed as a penalty in the loss (Figure below). It was run with 3 random seeds per case; the lightest feasible result is reported.
5. **PINN + SLSQP polish:** every PINN design is used as the starting point of a short Diff-FE + SLSQP run with exact equilibrium and exact gradients. This combines the PINN's solver-free search with an exact finish.

## How the PINN works

![PINN used for the design problem.](diff_fe/results/figures/pinn_diagram.png){width=6.3in}

- **Network:** input is a node's coordinates (normalized) plus a one-hot load-case id; output is the node's displacement $(u_x, u_y, u_z)$, scaled by $10^{-3}$ m. It has 3 hidden layers of 64 tanh neurons. Supports are enforced exactly by discarding the fixed degrees of freedom.
- **Physics residual:** with the current areas, $r = (K(A)\,u_{NN} - F)/F_{max}$. If $r = 0$, the network's displacements are the true FE solution.
- **Loss:** $\mathcal{L} = W(A)/W_0 + \text{AL}[g(A,u_{NN})] + \mu^T r + \tfrac{\rho}{2}\lVert r\rVert^2$, where AL is the augmented-Lagrangian term for the stress, buckling and displacement constraints.
- **Training:** first 5,000 steps fit the network to equilibrium of the starting design; then Adam updates the network weights and the area variables together for 120 × 500 steps. After every 500 steps the multipliers $\lambda$, $\mu$ are updated and the penalty $\rho$ is doubled (up to $10^4$).
- **Check:** the final areas are always re-analyzed with the exact FE model, so the weights and violations reported below are true values, not the network's own estimate.
- **Polish:** the trained areas are then passed to Diff-FE + SLSQP as its starting point, which removes the remaining extra weight in a few exact FE analyses.

This is an "all-at-once" formulation (simultaneous analysis and design): the design and the structural response are found together, instead of solving $Ku = F$ for every trial design.

# COMPARISON OF METHODS

| Case | Method | Weight (kg) | vs optimum | Max violation | FE analyses | Time (s) |
|:---|:---|---:|---:|---:|---:|---:|
| Case 1 | Current method: SLSQP + finite differences | 850.49 | +0.00 % | 0e+00 | 815 | 4.1 |
| Case 1 | Diff-FE + SLSQP (exact gradients) | 850.49 | +0.00 % | 0e+00 | 22 | 1.2 |
| Case 1 | Diff-FE + Adam (augmented Lagrangian) | 850.57 | +0.01 % | 0e+00 | 10041 | 16.0 |
| Case 1 | PINN (no FE solver) | 881.95 (seeds: 882, 885, 889) | +3.70 % | 0e+00 | 0 (training) | 357.2 |
| Case 1 | PINN + SLSQP polish | 850.49 (all 3 seeds) | +0.00 % | 0e+00 | 6 (polish) | 360.7 |
| Case 2 | Current method: SLSQP + finite differences | 852.16 | +0.00 % | 2e-11 | 963 | 4.3 |
| Case 2 | Diff-FE + SLSQP (exact gradients) | 852.16 | +0.00 % | 0e+00 | 26 | 0.3 |
| Case 2 | Diff-FE + Adam (augmented Lagrangian) | 853.65 | +0.17 % | 0e+00 | 10041 | 15.8 |
| Case 2 | PINN (no FE solver) | 864.64 (seeds: 865, 873, 923) | +1.46 % | 0e+00 | 0 (training) | 360.6 |
| Case 2 | PINN + SLSQP polish | 852.16 (all 3 seeds) | +0.00 % | 9e-11 | 8 (polish) | 360.6 |
| Case 3 | Current method: SLSQP + finite differences | 853.71 | +0.00 % | 1e-10 | 1037 | 4.7 |
| Case 3 | Diff-FE + SLSQP (exact gradients) | 853.71 | +0.00 % | 0e+00 | 28 | 0.3 |
| Case 3 | Diff-FE + Adam (augmented Lagrangian) | 856.85 | +0.37 % | 0e+00 | 10041 | 15.8 |
| Case 3 | PINN (no FE solver) | 865.66 (seeds: 866, 881, 1043) | +1.40 % | 0e+00 | 0 (training) | 331.4 |
| Case 3 | PINN + SLSQP polish | 853.71 (all 3 seeds) | +0.00 % | 2e-08 | 8 (polish) | 331.5 |
| All 3 together | Diff-FE + SLSQP (exact gradients) | 853.71 | +0.00 % | 1e-10 | 84 | 1.1 |
| All 3 together | Diff-FE + Adam (augmented Lagrangian) | 854.17 | +0.05 % | 0e+00 | 30123 | 16.6 |
| All 3 together | PINN (no FE solver) | 871.72 (seeds: 872, 878, 928) | +2.11 % | 0e+00 | 0 (training) | 342.4 |
| All 3 together | PINN + SLSQP polish | 853.71 (all 3 seeds) | +0.00 % | 7e-09 | 30 (polish) | 342.6 |

*"vs optimum" is relative to Diff-FE + SLSQP. FE analyses count the structural analyses (one per load case); for PINN + polish only the polish analyses are counted, and its time is training + polish. Each run used one CPU thread; the FE-based methods were timed one at a time, the PINN runs ran several at once. All final designs were checked with the exact FE model.*

![Best weight so far against the number of FE analyses (PINN: training steps). Log scale.](diff_fe/results/figures/convergence_comparison.png){width=6.3in}

![Final optimized weight of each method. Hollow diamonds are the individual PINN seeds.](diff_fe/results/figures/final_weight.png){width=6.3in}

![PINN training: design weight of every seed against training steps. Crosses: the same designs after the SLSQP polish.](diff_fe/results/figures/pinn_training.png){width=6.3in}

![Computational cost: structural analyses needed (left) and run time (right), log scale.](diff_fe/results/figures/cost_comparison.png){width=6.3in}

![Optimized member areas in Case 3. Only members 38 and 44 rise above the lower bound.](diff_fe/results/figures/areas_LC3.png){width=6.3in}

## Discussion

- **Same answer, far fewer analyses.** Diff-FE + SLSQP reaches exactly the same optimum as the original code in every case (850.49, 852.16 and 853.71 kg) but needs on average **37 times fewer structural analyses** and is about **10.2 times faster**. The saving comes only from replacing finite differences by exact gradients; with 72 design variables each finite-difference gradient costs 72 analyses, while an autograd gradient costs about one.
- **Adam is close but not exact.** Diff-FE + Adam ends 0.01–0.37 % above the optimum and needs about 10,000 analyses, because a first-order method with a fixed step budget approaches the constrained optimum slowly. It is useful when the problem is too large for SQP, not for a 72-variable problem.
- **The PINN alone is the weakest.** Without solving a single linear system the PINN finds feasible designs whose equilibrium error is small (displacement error $\le$ 0.8 % of the FE solution), but the best seed is 1.4–3.7 % above the optimum, training takes 6–6 minutes, and the result changes noticeably between random seeds (Case 3: 866 to 1043 kg). Careful tuning (pre-training, learning rate of the areas, penalty growth) was needed to get this far.
- **The polish step closes the gap.** Starting SLSQP from the PINN design reaches the exact optimum for **all 12 PINN runs**, including the worst seed (largest remaining difference < 0.001 %), with only 6–30 extra FE analyses and under 1.0 s. This is fewer analyses than Diff-FE + SLSQP from the default start, because the PINN design is already close. The total cost is still dominated by the PINN training.
- **All load cases at once.** The original code optimizes each load case separately, which gives three different designs. A real design must carry all three. Optimizing one design for Cases 1–3 together gives **853.71 kg**, the same as Case 3, because Case 3 is the sum of Cases 1 and 2 and governs every member.
- **Case 1 is not a real test.** In Case 1 the lower bound of 500 mm² is so large that no constraint is active, so every method only has to reach the bounds.

## Why the PINN designs are heavier

The clearest evidence is Case 1: no constraint is active and the answer is simply every member at 500 mm², yet the PINN stops 3.7–4.5 % above it. The extra weight therefore comes from the way the PINN optimizes, not from the structure:

1. **The design can only move as fast as the network can follow.** When an area changes, $K(A)$ changes and the network's displacements are no longer in equilibrium; the residual penalty pushes back until the network has adapted. The areas and the network chase each other, so the areas decrease slowly, visible as long noisy plateaus in the training plot.
2. **The last few mm² are the hardest.** Near the lower bound the sigmoid that keeps $A$ inside its bounds is almost flat, so the gradient with respect to $z$ is tiny and is drowned by noise from the penalty terms. Lightly loaded members (6, 16 and 24 in Case 3) stay at 580–810 mm² instead of 500 mm².
3. **Approximate displacements lead to a safety margin.** The stress and buckling checks use the network's displacements, which are 0.03–1 % off. The augmented-Lagrangian multipliers push the design to the safe side, so the PINN ends with stress ratios of about 0.98–0.99 where the optimum has exactly 1.00.
4. **A growing penalty can freeze the design.** As $\rho$ grows towards $10^4$, any change of area creates a large residual, so the areas stop moving. Case 3, seed 0 froze at about 1,043 kg.
5. **The problem is non-convex.** Network weights start at random values, and training the network and the design together has many local solutions, so the result depends on the seed. SLSQP with exact gradients has no randomness.

The polish step removes all five effects at once, because it uses the exact equilibrium and exact gradients.

## Challenges

Several challenges were faced during this project, some of which are:

1. Development of the 3D stiffness matrix and integrating it in the optimization loop.
2. The gradient-based optimization was sensitive to initial values and could converge to non-optimal or infeasible solutions.
3. The SQP needed many function evaluations to converge, because finite-difference gradients cost one analysis per design variable. Exact gradients from the differentiable FE model removed this cost.
4. The PINN was difficult to train: results depended strongly on the learning rates, penalty schedule, pre-training and random seed.

## Limitations

1. The analysis is valid only for linear-elastic members and cannot handle nonlinear analysis.
2. The radius of gyration is estimated from an empirical fit to the area, not from real sections.
3. The comparison uses a small problem where an FE analysis takes about a millisecond; the PINN's advantage of avoiding the linear solver does not pay off at this size.

## Improvements

1. Group members by symmetry and force pattern to reduce the number of design variables (16 groups in the standard 72-bar benchmark) and save time.
2. Use a lower minimum area (the benchmark uses 0.1 in² = 64.5 mm²) so that the constraints, and not the bounds, govern the design.
3. Optimize all load cases simultaneously as the default.
4. Use exact gradients with other optimizers (trust-region, MMA) and compare with global methods such as Particle Swarm Optimization (PSO) or a hybrid PSO–SQP.
5. Improve the PINN itself: projected (clipped) areas in place of the sigmoid, a slower penalty schedule, several network steps per design step, and L-BFGS in the final phase.
6. Use the PINN (with a polish step) or a surrogate network where the FE model is expensive (nonlinear or large structures), and choose discrete section sizes from a catalogue.

# CONCLUSION

The class project showed that SQP can minimize the weight of the 72-bar space truss while satisfying AISC ASD 1989 stress, buckling and displacement limits, giving 850.49, 852.16 and 853.71 kg for the three load cases. The extension showed that the most useful machine-learning tool for this problem is **automatic differentiation**, not a neural network: a differentiable FE model gives the same optimum with about 37 times fewer analyses. The PINN can design the truss without a finite element solver, but on its own it is slower, less accurate (1.4–3.7 % heavier) and less repeatable than the classical approach. Adding a short SLSQP polish step after training brings every PINN design to the exact optimum in 6–30 FE analyses, so the combination is reliable, though for a truss this small it is still far more expensive than Diff-FE + SLSQP alone.
