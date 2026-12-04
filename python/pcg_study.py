"""Preconditioned conjugate gradient (PCG) study for the 1D Poisson problem.

Python port of matlab/pcg_comparison_study.m. The CG algorithm is implemented
from scratch; SciPy is used only for sparse matrices and triangular solves.

    -u'' = f on (0, 1),  u(0) = u(1) = 0
    f(x) = -6 pi cos(3 pi x) + 9 pi^2 x sin(3 pi x),  exact solution u(x) = x sin(3 pi x)

Run:  python python/pcg_study.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve_triangular

ROOT = Path(__file__).resolve().parents[1]


def poisson_matrix(n_intervals):
    """Sparse central-difference matrix for -u'' with Dirichlet boundaries."""
    h = 1.0 / n_intervals
    n = n_intervals - 1
    return sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr") / h**2


def pcg(A, b, apply_Minv, tol=1e-10, max_iter=100_000):
    """Preconditioned CG. Stops when ||r|| / ||b|| <= tol (same criterion as MATLAB's pcg)."""
    x = np.zeros_like(b)
    r = b.copy()
    z = apply_Minv(r)
    p = z.copy()
    rz = r @ z
    norm_b = np.linalg.norm(b)
    for k in range(1, max_iter + 1):
        Ap = A @ p
        alpha = rz / (p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        if np.linalg.norm(r) / norm_b <= tol:
            return x, k
        z = apply_Minv(r)
        rz_new = r @ z
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, max_iter


def ichol0(A):
    """Incomplete Cholesky factor with zero fill-in (lower triangular, A ~ L L^T)."""
    A = sp.tril(A, format="csr").tolil()
    n = A.shape[0]
    L = sp.lil_matrix((n, n))
    rows = [dict(zip(A.rows[i], A.data[i])) for i in range(n)]
    for i in range(n):
        for j in sorted(rows[i]):
            s = rows[i][j] - sum(L[i, k] * L[j, k] for k in rows[i] if k < j and L[j, k] != 0)
            L[i, j] = np.sqrt(s) if i == j else s / L[j, j]
    return L.tocsr()


def preconditioners(A):
    d = A.diagonal()
    D = sp.diags(d)
    lower = (D + sp.tril(A, -1)).tocsr()
    upper = (D + sp.triu(A, 1)).tocsr()
    Lc = ichol0(A)
    LcT = Lc.T.tocsr()
    return {
        "No preconditioner": lambda r: r,
        "Jacobi": lambda r: r / d,
        "SSOR": lambda r: spsolve_triangular(upper, d * spsolve_triangular(lower, r, lower=True), lower=False),
        "IC(0)": lambda r: spsolve_triangular(LcT, spsolve_triangular(Lc, r, lower=True), lower=False),
    }


def main():
    sizes = [8, 16, 32, 64, 128, 256, 512, 1024]
    table = {name: [] for name in ["No preconditioner", "Jacobi", "SSOR", "IC(0)"]}
    errors = []
    for n_int in sizes:
        h = 1.0 / n_int
        x = np.arange(1, n_int) * h
        f = -6 * np.pi * np.cos(3 * np.pi * x) + 9 * np.pi**2 * x * np.sin(3 * np.pi * x)
        A = poisson_matrix(n_int)
        for name, Minv in preconditioners(A).items():
            u, its = pcg(A, f, Minv)
            table[name].append(its)
        errors.append(np.sqrt(h * np.sum((u - x * np.sin(3 * np.pi * x)) ** 2)))

    header = f"{'h':>8} | {'none':>5} | {'Jacobi':>6} | {'SSOR':>5} | {'IC(0)':>5} | {'L2 error':>9}"
    lines = [header, "-" * len(header)]
    for i, n_int in enumerate(sizes):
        lines.append(f"{'1/' + str(n_int):>8} | {table['No preconditioner'][i]:>5} | {table['Jacobi'][i]:>6} | "
                     f"{table['SSOR'][i]:>5} | {table['IC(0)'][i]:>5} | {errors[i]:>9.2e}")
    report = "\n".join(lines)
    print(report)
    (ROOT / "results" / "pcg_iterations.txt").write_text(report + "\n")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    styles = {"No preconditioner": ("#7a8290", "o-"), "Jacobi": ("#b9c0bd", "s--"),
              "SSOR": ("#0d7680", "o-"), "IC(0)": ("#d7301f", "D-")}
    for name, its in table.items():
        colour, style = styles[name]
        ax.loglog(sizes, its, style, color=colour, lw=2, label=name)
    ax.set_xticks(sizes, [f"1/{n}" for n in sizes])
    ax.minorticks_off()
    ax.set_xlabel("Mesh width h")
    ax.set_ylabel("CG iterations to reach tol = 1e-10")
    ax.set_title("Preconditioned CG on the 1D Poisson problem")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "pcg_iterations.png", dpi=150)


if __name__ == "__main__":
    main()
