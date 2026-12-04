# Preconditioned Solvers for Large Sparse Systems

How much does preconditioning speed up the conjugate gradient (CG) method? This study solves a finite-difference Poisson problem on meshes from 7 to 1,023 unknowns and compares four preconditioners, in MATLAB and in a from-scratch Python implementation.

![PCG iterations vs mesh width](figures/pcg_iterations.png)

## Problem

$$-u''(x) = f(x) \text{ on } (0,1), \quad u(0) = u(1) = 0, \quad f(x) = -6\pi\cos(3\pi x) + 9\pi^2 x\sin(3\pi x)$$

with exact solution $u(x) = x\sin(3\pi x)$. Central differences give a sparse, symmetric positive definite tridiagonal system $A\mathbf{u} = \mathbf{f}$, which CG can solve.

## Results

CG iterations to reach a relative residual of $10^{-10}$:

| h | No preconditioner | Jacobi | SSOR | IC(0) | L² error |
|---:|---:|---:|---:|---:|---:|
| 1/8 | 4 | 4 | 7 | 1 | 5.1e-2 |
| 1/32 | 16 | 16 | 20 | 1 | 3.0e-3 |
| 1/128 | 64 | 64 | 56 | 1 | 1.9e-4 |
| 1/256 | 128 | 128 | 101 | 1 | 4.6e-5 |
| 1/512 | 256 | 256 | 189 | 1 | 1.2e-5 |
| 1/1024 | 512 | 512 | **342** | **1** | 2.9e-6 |

Full table: [`results/pcg_iterations.txt`](results/pcg_iterations.txt)

## What the results show

- **No preconditioner:** iterations double every time h is halved. The condition number of $A$ grows like $h^{-2}$, and CG's iteration count grows with its square root.
- **Jacobi gives no gain at all.** That is expected, not a bug: every diagonal entry of $A$ is the same ($2/h^2$), so Jacobi only rescales the system, and CG is invariant to that.
- **SSOR** costs more on coarse meshes, but its advantage grows with problem size: **33% fewer iterations at h = 1/1024**.
- **IC(0) converges in one iteration.** For a tridiagonal matrix, the incomplete Cholesky factorisation has no fill-in to drop, so it *is* the exact Cholesky factorisation. In 2D or 3D this no longer holds, which is where IC(0) becomes a genuine approximation.
- **Discretisation error** falls by a factor of 4 each time h is halved, confirming the method's second-order accuracy.

## Implementation

- `matlab/pcg_comparison_study.m`: MATLAB study using sparse matrices (`spdiags`), the built-in `pcg`, SSOR passed as two triangular factors, and `ichol` for IC(0).
- `python/pcg_study.py`: the same study in Python, with the **PCG algorithm and the IC(0) factorisation written from scratch**. SciPy is used only for sparse storage and triangular solves.

## How to run

```bash
# Python
pip install -r requirements.txt
python python/pcg_study.py

# MATLAB
>> pcg_comparison_study
```

## Tools

MATLAB, Python, NumPy, SciPy (sparse), Matplotlib

## Context

Based on an exercise in *Numerical Mathematics II*, MSc Computational Science, Freie Universität Berlin. The original MATLAB script covered parts (a)–(c) with dense matrices. This version adds the IC(0) preconditioner, sparse storage, the finer meshes up to h = 1/1024, and the Python implementation.
