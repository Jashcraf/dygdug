"""
AI Disclosure: This module was written by Claude Fable 5, via Claude Code

Native optimizers for coronagraph design problems.

Hosts three dense linear-program solvers with one interface and result type:

:func:`linprog_interior`
    Mehrotra's predictor-corrector interior-point method.
:func:`linprog_simplex`
    Bounded dual simplex with a bound-flipping ratio test.
:func:`linprog_highs`
    The HiGHS dual simplex in scipy, CPU only, as a reference.

The first two are written only against the prysm backend, so the same code
runs on numpy (CPU) or, after ``prysm.mathops.set_backend_to_cupy()``, on
cupy (GPU).

The stateful classes :class:`InteriorPoint`, :class:`Simplex` and
:class:`HiGHS` take a :class:`~dygdug.models.Coronagraph` and build the
apodizer LP from it (see :class:`LinearOptimizer`), so callers do not
assemble the matrices by hand.

The solver targets the LP structure that arises in apodizer design (see the
ExactLP how-to): a **dense** constraint matrix with far fewer rows than
columns and a finite box on every variable,

    minimize    c^T x
    subject to  A x <= b,   l <= x <= u.

Each interior-point iteration reduces (via the normal equations) to forming
``A D^-1 A^T`` — one large GEMM — and one Cholesky factorization of an
``m x m`` matrix, where ``m`` is the *row* count.  For apodizer problems
``m = 4 * n_darkhole << n_pixels``, so the per-iteration cost is dominated by
the GEMM, which is exactly the operation GPUs accelerate best.  Convergence
is typically 20-40 iterations regardless of problem size.

Vertex caveat
-------------
:func:`linprog_interior` converges to the *analytic center of the optimal face*,
not to a vertex.  When the optimal face is not a single point, the solution
can carry more fractional (strictly-interior) entries than the vertex that
:func:`linprog_simplex` or :func:`linprog_highs` returns.  For binary-apodizer work this
only changes the size of the residue handed to the finishing step (e.g. the
AugmentedLagrangian pin ladder); the objective value is the same global
optimum.
"""

import warnings
from collections import namedtuple
from time import perf_counter

import numpy as onp
from prysm.mathops import linalg, np

from dygdug.backend import asbackend, asnumpy, sync_coronagraph
from dygdug.models import Coronagraph

LPResult = namedtuple(
    "LPResult",
    [
        "x",            # primal solution, length n
        "y",            # dual variables for A x <= b, length m
        "status",       # 0 converged, 1 iteration limit, 2 infeasible (heuristic), 3 numerical failure
        "message",
        "iterations",
        "fun",          # primal objective c^T x
        "duality_gap",  # complementarity gap, absolute
        "primal_residual",  # ||max(Ax - b, 0)||_inf
        "dual_residual",    # ||c + A^T y - z_l + z_u||_inf
    ],
)

_TERM = {
    0: "converged",
    1: "iteration limit reached",
    2: "primal infeasible (heuristic detection)",
    3: "numerical failure in Cholesky factorization",
}


def _chol_solve(L, rhs):
    """Solve ``(L L^T) sol = rhs`` given a lower-triangular Cholesky factor."""
    tmp = linalg.solve_triangular(L, rhs, lower=True)
    return linalg.solve_triangular(L.T, tmp, lower=False)


def _validate_lp(c, A_ub, b_ub, lower_bounds, upper_bounds):
    """Coerce LP data onto the active backend and check shapes and bounds."""
    c = np.asarray(c, dtype=float).ravel()
    A = np.asarray(A_ub, dtype=float)
    b = np.asarray(b_ub, dtype=float).ravel()
    if A.ndim != 2:
        raise ValueError("A_ub must be 2-D")
    m, n = A.shape
    if c.size != n or b.size != m:
        raise ValueError(
            f"shape mismatch: A_ub is {m}x{n}, c has {c.size}, b_ub has {b.size}"
        )

    def _bound(value, default):
        if value is None:
            value = default
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 0:
            arr = np.full(n, float(arr))
        if arr.size != n:
            raise ValueError(f"bound has length {arr.size}, expected {n}")
        return arr.ravel().copy()

    l = _bound(lower_bounds, 0.0)
    u = _bound(upper_bounds, 1.0)
    if not (bool(np.all(np.isfinite(l))) and bool(np.all(np.isfinite(u)))):
        raise ValueError("bounds must be finite (they bound the LP)")
    if bool(np.any(u <= l)):
        raise ValueError("upper_bounds must exceed lower_bounds elementwise")
    return c, A, b, l, u


def linprog_interior(
    c,
    A_ub,
    b_ub,
    lower_bounds=None,
    upper_bounds=None,
    x0=None,
    tol=1e-8,
    max_iter=100,
    verbose=False,
):
    """Solve ``min c^T x  s.t.  A_ub x <= b_ub,  l <= x <= u`` (dense IPM).

    Parameters
    ----------
    c : ndarray
        Objective vector, length n.  For maximum throughput pass ``-ones(n)``.
    A_ub : ndarray
        Dense inequality matrix, shape (m, n).  Row count m may be smaller or
        larger than n; the normal-equations system solved per iteration is
        m x m, so the solver is most efficient when m < n.
    b_ub : ndarray
        Inequality right-hand side, length m.
    lower_bounds, upper_bounds : ndarray or float, optional
        Finite box on every variable; scalars broadcast.  Default ``0`` / ``1``
        (the apodizer box).  Finiteness is required — it is what guarantees
        the LP is bounded, and the algorithm exploits it.
    x0 : ndarray, optional
        Initial point; clipped safely into the interior of the box.  A good
        warm start (e.g. a previous design) mostly helps the first few
        iterations; interior-point methods gain less from warm starts than
        simplex.
    tol : float, optional
        Relative tolerance applied to primal feasibility, dual feasibility,
        and the complementarity gap.
    max_iter : int, optional
        Iteration cap; each iteration is one GEMM + one Cholesky.
    verbose : bool, optional
        Print per-iteration residuals.

    Returns
    -------
    LPResult
        Named tuple; ``status == 0`` means all three optimality measures fell
        below ``tol``.  Arrays live on the active prysm backend (cupy arrays
        on GPU) — call ``dygdug.backend.asnumpy`` if you need them on the host.

    Notes
    -----
    Implements Mehrotra's predictor-corrector method (Mehrotra 1992; Nocedal
    & Wright ch. 14) on the perturbed KKT system of the slack form

    ``Ax + w = b``, ``w >= 0``, ``l <= x <= u`` with multipliers ``y`` (rows),
    ``z_l``/``z_u`` (bounds).  Eliminating ``w``, ``z_l``, ``z_u`` reduces each
    Newton step to the SPD normal equations

    ``[A D^-1 A^T + diag(w/y)] dy = rhs``,  ``D = diag(z_l/p + z_u/q)``,

    with ``p = x - l``, ``q = u - x``.
    """
    c, A, b, l, u = _validate_lp(c, A_ub, b_ub, lower_bounds, upper_bounds)
    m, n = A.shape

    span = u - l
    # Strictly interior start.
    if x0 is None:
        x = l + 0.5 * span
    else:
        x = np.asarray(x0, dtype=float).ravel().copy()
        margin = 0.05 * span
        x = np.clip(x, l + margin, u - margin)

    # Positive initializations for slacks/multipliers.  The start may be
    # primal-infeasible (r_p != 0); the infeasible-start IPM drives it out.
    w = np.maximum(b - A @ x, 1.0)
    y = np.ones(m)
    z_scale = 1.0 + float(np.max(np.abs(c)))
    z_l = np.full(n, z_scale)
    z_u = np.full(n, z_scale)

    b_norm = 1.0 + float(np.max(np.abs(b)))
    c_norm = 1.0 + float(np.max(np.abs(c)))
    n_comp = m + 2 * n

    status, iteration = 1, 0
    for iteration in range(1, max_iter + 1):
        p = x - l
        q = u - x

        r_d = c + A.T @ y - z_l + z_u        # dual residual
        r_p = A @ x + w - b                  # primal residual
        gap = float(w @ y + p @ z_l + q @ z_u)
        mu = gap / n_comp
        obj = float(c @ x)

        rel_p = float(np.max(np.abs(r_p))) / b_norm
        rel_d = float(np.max(np.abs(r_d))) / c_norm
        rel_g = gap / (1.0 + abs(obj))
        if verbose:
            print(
                f"iter {iteration:3d}: obj {obj:+.6e} mu {mu:.2e} "
                f"rp {rel_p:.2e} rd {rel_d:.2e} gap {rel_g:.2e}"
            )
        if rel_p < tol and rel_d < tol and rel_g < tol:
            status = 0
            break

        # Heuristic infeasibility: dual variables blowing up while primal
        # infeasibility persists.  There is no Farkas certificate here.
        if float(np.max(y)) > 1e12 * c_norm and rel_p > 1e3 * tol:
            status = 2
            break

        # Normal equations M dy = rhs, M = A D^-1 A^T + diag(w/y).
        d = z_l / p + z_u / q
        dinv = 1.0 / d
        M = (A * dinv[None, :]) @ A.T
        wy = w / y
        idx = np.arange(m)
        M[idx, idx] += wy
        reg = 1e-14 * float(np.mean(M[idx, idx]))
        L = None
        for _ in range(4):
            M[idx, idx] += reg
            try:
                Lc = np.linalg.cholesky(M)
            except Exception:
                Lc = None
            # cupy's cholesky can emit NaNs instead of raising on a matrix
            # that is not numerically positive definite; check explicitly.
            if Lc is not None and bool(np.all(np.isfinite(Lc))):
                L = Lc
                break
            reg *= 1e4
        if L is None:
            status = 3
            break

        def newton(r3, r4, r5):
            """Newton step for complementarity residuals r3, r4, r5."""
            g = r_d + r4 / p - r5 / q
            rhs = r_p - r3 / y - A @ (g * dinv)
            dy = _chol_solve(L, rhs)
            dx = -(g + A.T @ dy) * dinv
            dw = -(r3 + w * dy) / y
            dzl = -(r4 + z_l * dx) / p
            dzu = (z_u * dx - r5) / q
            return dx, dw, dy, dzl, dzu

        def steplens(dx, dw, dy, dzl, dzu):
            """Max feasible primal/dual step lengths (nonnegativity)."""

            def ratio(v, dv):
                neg = dv < 0
                if not bool(np.any(neg)):
                    return 1.0
                return min(1.0, float(np.min(-v[neg] / dv[neg])))

            a_p = min(ratio(w, dw), ratio(p, dx), ratio(q, -dx))
            a_d = min(ratio(y, dy), ratio(z_l, dzl), ratio(z_u, dzu))
            return a_p, a_d

        # Predictor (affine scaling) step: sigma = 0.
        aff = newton(w * y, p * z_l, q * z_u)
        a_p, a_d = steplens(*aff)
        dx_a, dw_a, dy_a, dzl_a, dzu_a = aff
        mu_aff = (
            float(
                (w + a_p * dw_a) @ (y + a_d * dy_a)
                + (p + a_p * dx_a) @ (z_l + a_d * dzl_a)
                + (q - a_p * dx_a) @ (z_u + a_d * dzu_a)
            )
            / n_comp
        )
        sigma = min(1.0, max((mu_aff / mu) ** 3, 1e-8))

        # Corrector: recenter toward sigma*mu and cancel second-order terms.
        smu = sigma * mu
        step = newton(
            w * y + dw_a * dy_a - smu,
            p * z_l + dx_a * dzl_a - smu,
            q * z_u - dx_a * dzu_a - smu,
        )
        a_p, a_d = steplens(*step)
        eta = 0.99 if mu > 1e-6 else 0.999
        a_p = min(1.0, eta * a_p)
        a_d = min(1.0, eta * a_d)

        dx, dw, dy, dzl, dzu = step
        x = x + a_p * dx
        w = w + a_p * dw
        y = y + a_d * dy
        z_l = z_l + a_d * dzl
        z_u = z_u + a_d * dzu

    viol = float(np.max(np.maximum(A @ x - b, 0.0)))
    r_d_final = float(np.max(np.abs(c + A.T @ y - z_l + z_u)))
    gap = float(w @ y + (x - l) @ z_l + (u - x) @ z_u)
    return LPResult(
        x=x,
        y=y,
        status=status,
        message=_TERM[status],
        iterations=iteration,
        fun=float(c @ x),
        duality_gap=gap,
        primal_residual=viol,
        dual_residual=r_d_final,
    )

def linprog_highs(
    c,
    A_ub,
    b_ub,
    lower_bounds=None,
    upper_bounds=None,
    x0=None,
    tol=None,
    max_iter=None,
    verbose=False,
):
    """Solve ``min c^T x  s.t.  A_ub x <= b_ub,  l <= x <= u`` (dual simplex).

    Same interface and result type as :func:`linprog_interior`, backed by the HiGHS
    dual simplex in :func:`scipy.optimize.linprog`.  Simplex returns a
    *vertex* of the optimal face, so it carries at most ``m`` fractional
    entries, where :func:`linprog_interior` returns the analytic center of the face.
    HiGHS runs on the CPU: inputs are copied to the host, and the result is
    copied back to the active prysm backend.

    Parameters
    ----------
    c, A_ub, b_ub, lower_bounds, upper_bounds
        As in :func:`linprog_interior`.
    x0 : ndarray, optional
        Accepted for interface compatibility and ignored; scipy's HiGHS
        interface takes no starting point.
    tol : float, optional
        Primal and dual feasibility tolerance passed to HiGHS.  HiGHS applies
        it as an *absolute* tolerance, so it should be set relative to the
        scale of ``b_ub``.  ``None`` (default) keeps the HiGHS default (1e-7).
    max_iter : int, optional
        Simplex iteration cap.  ``None`` (default) leaves it to HiGHS.
    verbose : bool, optional
        Print the HiGHS log.

    Returns
    -------
    LPResult
        ``y`` holds the row duals with the sign convention of :func:`linprog_interior`
        (``y >= 0``, ``c + A^T y - z_l + z_u = 0``).
    """
    from scipy.optimize import linprog as _scipy_linprog

    c = onp.asarray(asnumpy(c), dtype=float).ravel()
    A = onp.asarray(asnumpy(A_ub), dtype=float)
    b = onp.asarray(asnumpy(b_ub), dtype=float).ravel()
    if A.ndim != 2:
        raise ValueError("A_ub must be 2-D")
    m, n = A.shape
    if c.size != n or b.size != m:
        raise ValueError(
            f"shape mismatch: A_ub is {m}x{n}, c has {c.size}, b_ub has {b.size}"
        )

    def _bound(value, default):
        if value is None:
            value = default
        arr = onp.asarray(asnumpy(value), dtype=float)
        if arr.ndim == 0:
            arr = onp.full(n, float(arr))
        if arr.size != n:
            raise ValueError(f"bound has length {arr.size}, expected {n}")
        return arr.ravel().copy()

    l = _bound(lower_bounds, 0.0)
    u = _bound(upper_bounds, 1.0)
    if not (onp.all(onp.isfinite(l)) and onp.all(onp.isfinite(u))):
        raise ValueError("bounds must be finite (they bound the LP)")
    if onp.any(u <= l):
        raise ValueError("upper_bounds must exceed lower_bounds elementwise")

    options = {"disp": bool(verbose)}
    if tol is not None:
        options["primal_feasibility_tolerance"] = float(tol)
        options["dual_feasibility_tolerance"] = float(tol)
    if max_iter is not None:
        options["maxiter"] = int(max_iter)

    res = _scipy_linprog(
        c,
        A_ub=A,
        b_ub=b,
        bounds=onp.column_stack([l, u]),
        method="highs-ds",
        options=options,
    )

    # scipy: 0 optimal, 1 iteration limit, 2 infeasible, 3 unbounded,
    # 4 numerical difficulties.  A finite box rules out unboundedness.
    status = {0: 0, 1: 1, 2: 2}.get(int(res.status), 3)
    if res.x is None:
        x = onp.full(n, onp.nan)
        y = onp.full(m, onp.nan)
        z_l = z_u = onp.full(n, onp.nan)
    else:
        x = res.x
        # scipy marginals are d(objective)/d(rhs): <= 0 for A_ub rows and
        # upper bounds, >= 0 for lower bounds.  Convert to linprog_interior's signs.
        y = -res.ineqlin.marginals
        z_l = res.lower.marginals
        z_u = -res.upper.marginals

    w = b - A @ x
    viol = float(onp.max(onp.maximum(-w, 0.0)))
    r_d = float(onp.max(onp.abs(c + A.T @ y - z_l + z_u)))
    gap = float(w @ y + (x - l) @ z_l + (u - x) @ z_u)
    return LPResult(
        x=asbackend(x),
        y=asbackend(y),
        status=status,
        message="primal infeasible" if status == 2
        else _TERM[status] if status != 3 else str(res.message),
        iterations=int(getattr(res, "nit", 0)),
        fun=float(c @ x),
        duality_gap=gap,
        primal_residual=viol,
        dual_residual=r_d,
    )


def linprog_simplex(
    c,
    A_ub,
    b_ub,
    lower_bounds=None,
    upper_bounds=None,
    x0=None,
    tol=1e-9,
    max_iter=None,
    refactor_every=100,
    verbose=False,
):
    """Solve ``min c^T x  s.t.  A_ub x <= b_ub,  l <= x <= u`` (dense dual simplex).

    Same interface and result type as :func:`linprog_interior`, and like it
    written only against the prysm backend, so it runs on numpy (CPU) or cupy
    (GPU).  Simplex returns a *vertex* of the optimal face: at most ``m``
    entries of ``x`` lie strictly inside the box.

    Parameters
    ----------
    c, A_ub, b_ub, lower_bounds, upper_bounds
        As in :func:`linprog_interior`.  Every variable needs a finite box.
    x0 : ndarray, optional
        Accepted for interface compatibility and ignored.  The dual simplex
        starts from the slack basis, which is dual feasible for any box LP;
        an arbitrary primal point does not give a dual-feasible basis.
    tol : float, optional
        Absolute primal feasibility tolerance (on ``A_ub x <= b_ub`` and the
        box) and dual feasibility tolerance (on reduced costs).  Like HiGHS,
        this is absolute, so scale rows to ``O(1)`` budgets first if their
        right-hand sides are tiny; :class:`Simplex` does this for you.
    max_iter : int, optional
        Iteration cap.  Default ``10 * (m + n)``.
    refactor_every : int, optional
        Recompute the basis inverse from scratch every this many pivots, to
        stop rank-1 update round-off from accumulating.  Each refactor is one
        ``m x m`` inversion.
    verbose : bool, optional
        Print progress every ``refactor_every`` iterations.

    Returns
    -------
    LPResult
        ``status`` 0 optimal, 1 iteration limit, 2 primal infeasible (the
        dual ray is a certificate, not a heuristic), 3 numerical failure
        (singular basis).  ``iterations`` counts pivots.  Arrays live on the
        active prysm backend.

    Notes
    -----
    Bounded dual simplex (Koberstein 2005, *The dual simplex method,
    techniques for a fast and stable implementation*) on the slack form
    ``A x + w = b``, ``w >= 0``, ``l <= x <= u``.

    * **Start.** All slacks basic; each ``x_j`` at the bound that makes its
      reduced cost ``c_j`` dual feasible (lower if ``c_j >= 0``, else upper).
      No phase 1 is needed, because every structural variable is boxed.
    * **Pricing.** Dual steepest edge: the leaving row maximizes
      ``infeasibility^2 / ||e_r^T B^-1||^2``.  The weights are updated by
      the exact recurrence (one GEMV per pivot) and recomputed from
      scratch at each refactorization.
    * **Ratio test.** Bound-flipping ("long-step") ratio test with a Harris
      tolerance pass.  Boxed nonbasics whose breakpoints are passed flip to
      their other bound, so one pivot can move many apodizer pixels.
    * **Update.** Rank-1 update of the explicit dense ``B^-1``.

    Per pivot, the dense work is one GEMV with ``A^T`` (``O(m n)``), two
    GEMVs with ``B^-1`` and one rank-1 update of it (``O(m^2)``), all as
    whole-array operations, so the GPU does the arithmetic.  Each pivot does need a few device-to-host
    scalar reads, so a GPU pays off only once ``m`` and ``n`` are large.
    """
    c, A, b, l, u = _validate_lp(c, A_ub, b_ub, lower_bounds, upper_bounds)
    m, n = A.shape
    N = n + m
    if max_iter is None:
        max_iter = 10 * (m + n)
    tol = float(tol)

    # Full variable vector: n structurals then m slacks.
    lo = np.concatenate([l, np.zeros(m)])
    up = np.concatenate([u, np.full(m, np.inf)])
    span = up - lo
    cost = np.concatenate([c, np.zeros(m)])

    # Dual-feasible slack basis.
    basis = np.arange(n, N)
    is_basic = np.zeros(N, dtype=bool)
    is_basic[n:] = True
    at_upper = np.zeros(N, dtype=bool)
    at_upper[:n] = c < 0

    def nonbasic_values():
        xv = np.where(at_upper, up, lo)
        return np.where(is_basic, 0.0, xv)

    def column(j):
        """Column j of [A I] as a dense m-vector."""
        if j < n:
            return A[:, j]
        e = np.zeros(m)
        e[j - n] = 1.0
        return e

    def refactor():
        """Recompute B^-1, basic values, reduced costs from scratch."""
        B = np.zeros((m, m))
        bx = basis < n
        pos_x = np.flatnonzero(bx)
        pos_s = np.flatnonzero(~bx)
        B[:, pos_x] = A[:, basis[pos_x]]
        B[basis[pos_s] - n, pos_s] = 1.0
        try:
            Binv = np.linalg.inv(B)
        except Exception:
            return None
        if not bool(np.all(np.isfinite(Binv))):
            return None
        ys = Binv.T @ cost[basis]
        d = cost - np.concatenate([A.T @ ys, ys])
        d[is_basic] = 0.0
        # Round-off can leave boxed nonbasics slightly dual infeasible; a
        # bound flip restores dual feasibility exactly.
        flip = (~is_basic) & np.isfinite(span) & (
            (at_upper & (d > tol)) | (~at_upper & (d < -tol))
        )
        at_upper[flip] = ~at_upper[flip]
        xn = nonbasic_values()
        xB = Binv @ (b - (A @ xn[:n] + xn[n:]))
        return Binv, xB, d

    state = refactor()
    if state is None:
        raise RuntimeError("slack basis is singular; this cannot happen")
    Binv, xB, d = state
    weights = np.ones(m)  # exact: B^-1 = I for the slack basis
    outer_buf = np.empty((m, m))

    status, it, since_refactor = 1, 0, 0
    message = None
    while it < max_iter:
        # --- pricing: leaving row by dual steepest edge -------------------
        lo_B, up_B = lo[basis], up[basis]
        below = xB < lo_B - tol
        above = xB > up_B + tol
        infeas = np.where(below, xB - lo_B, np.where(above, xB - up_B, 0.0))
        score = infeas * infeas / weights
        r = int(np.argmax(score))
        if float(score[r]) <= 0.0:
            if since_refactor == 0:
                status = 0
                break
            # Confirm optimality on a fresh factorization; drift in the
            # updated B^-1 can hide a small infeasibility.
            state = refactor()
            if state is None:
                status = 3
                break
            Binv, xB, d = state
            weights = np.sum(Binv * Binv, axis=1)
            since_refactor = 0
            continue
        to_lower = bool(below[r])
        target = float(lo_B[r]) if to_lower else float(up_B[r])
        p = int(basis[r])

        # --- pivot row ---------------------------------------------------
        rho = Binv[r].copy()
        alpha = np.concatenate([A.T @ rho, rho])
        alpha[is_basic] = 0.0
        sgn = 1.0 if to_lower else -1.0
        ah = sgn * alpha
        abs_a = np.abs(alpha)
        piv_tol = 1e-9 * max(1.0, float(np.max(abs_a)))
        cand_mask = (~is_basic) & (abs_a > piv_tol) & (
            (~at_upper & (ah < 0)) | (at_upper & (ah > 0))
        )
        cand = np.flatnonzero(cand_mask)
        if cand.size == 0:
            status, message = 2, "primal infeasible"
            break

        # --- bound-flipping ratio test + Harris pass -----------------------
        ratio = np.abs(d[cand]) / abs_a[cand]
        order = np.argsort(ratio)
        cand, ratio = cand[order], ratio[order]
        slope = abs(float(infeas[r]))
        cum = np.cumsum(abs_a[cand] * span[cand])
        # cum is nondecreasing, so this is searchsorted(cum, slope, "left");
        # a count keeps the scalar on the device side for cupy.
        k = int(np.count_nonzero(cum < slope))
        if k >= cand.size:
            # Slope still positive after every breakpoint: the dual is
            # unbounded, so the primal is infeasible.
            status, message = 2, "primal infeasible"
            break
        tail = cand[k:]
        harris = float(np.min((np.abs(d[tail]) + tol) / abs_a[tail]))
        ok = ratio[k:] <= harris
        q = int(tail[int(np.argmax(np.where(ok, abs_a[tail], -1.0)))])
        flipped = cand[:k]
        t = sgn * float(np.abs(d[q]) / abs_a[q])

        # --- entering column, consistency check --------------------------
        acol = Binv @ column(q) if q < n else Binv[:, q - n].copy()
        a_rq = float(acol[r])
        if abs(a_rq - float(alpha[q])) > 1e-6 * (1.0 + abs(a_rq)):
            state = refactor()
            if state is None:
                status = 3
                break
            Binv, xB, d = state
            weights = np.sum(Binv * Binv, axis=1)
            since_refactor = 0
            continue

        # --- apply: flips, primal step, dual step ------------------------
        if flipped.size:
            # flipped are structurals (finite span) by construction
            delta = np.where(at_upper[flipped], -span[flipped], span[flipped])
            at_upper[flipped] = ~at_upper[flipped]
            xB = xB - Binv @ (A[:, flipped] @ delta)
        x_q = float(up[q]) if bool(at_upper[q]) else float(lo[q])
        theta = (float(xB[r]) - target) / a_rq
        xB = xB - theta * acol
        xB[r] = x_q + theta

        d = d + t * alpha
        d[q] = 0.0
        d[p] = t

        # --- dual steepest-edge weights, exact recurrence ------------------
        # Row i of the new B^-1 is row_i - (a_iq / a_rq) row_r, so its norm
        # follows from the dot products of every old row with row r: one
        # GEMV instead of recomputing all m row norms.
        dots = Binv @ rho
        ratio_q = acol / a_rq
        w_r = float(dots[r])
        weights = weights - 2.0 * ratio_q * dots + ratio_q * ratio_q * w_r
        weights[r] = w_r / (a_rq * a_rq)
        np.maximum(weights, 1e-12, out=weights)

        # --- basis change, rank-1 update of B^-1 ---------------------------
        # The outer product goes into a preallocated buffer, so the update
        # allocates nothing; on cupy both lines are single kernels.
        row_r = rho / a_rq
        np.multiply(acol[:, None], row_r[None, :], out=outer_buf)
        Binv -= outer_buf
        Binv[r] = row_r
        basis[r] = q
        is_basic[q] = True
        is_basic[p] = False
        at_upper[p] = not to_lower

        it += 1
        since_refactor += 1
        if since_refactor >= refactor_every:
            state = refactor()
            if state is None:
                status = 3
                break
            Binv, xB, d = state
            weights = np.sum(Binv * Binv, axis=1)
            since_refactor = 0
            if verbose:
                xv = nonbasic_values()
                xv[basis] = xB
                pinf = float(np.sum(np.maximum(lo[basis] - xB, 0)
                                    + np.maximum(xB - up[basis], 0)))
                print(f"iter {it:6d}: obj {float(c @ xv[:n]):+.6e} "
                      f"primal infeasibility {pinf:.2e}")

    xv = nonbasic_values()
    xv[basis] = xB
    x = np.clip(xv[:n], l, u)
    ys = Binv.T @ cost[basis]
    y = -ys  # linprog_interior sign convention: y >= 0
    dx = c + A.T @ y
    z_l = np.maximum(dx, 0.0)
    z_u = np.maximum(-dx, 0.0)
    w = b - A @ x
    viol = float(np.max(np.maximum(-w, 0.0)))
    r_d = max(
        float(np.max(np.abs(c + A.T @ y - z_l + z_u))),
        float(np.max(np.maximum(-y, 0.0))),
    )
    gap = float(np.maximum(w, 0) @ np.maximum(y, 0) + (x - l) @ z_l + (u - x) @ z_u)
    if message is None:
        message = {0: "optimal", 1: _TERM[1], 3: _TERM[3]}[status]
    return LPResult(
        x=x,
        y=y,
        status=status,
        message=message,
        iterations=it,
        fun=float(c @ x),
        duality_gap=gap,
        primal_residual=viol,
        dual_residual=r_d,
    )


class LinearOptimizer:
    """Apodizer linear program built from a :class:`~dygdug.models.Coronagraph`.

    Builds, once at construction, the LP the how-tos assemble by hand.  With
    the pupil amplitude ``x`` (one value per optimizable pixel), the
    coronagraphic dark-hole field is affine, ``E = A x + b``.  The LP

        maximize    w^T x
        subject to  |Re a_k| <= s,  |Im a_k| <= s,   a = (A x + b) / sqrt(norm)
                    lower_bounds <= x <= upper_bounds

    with ``s = sqrt(contrast / 2)`` keeps every dark-hole pixel at or below
    ``contrast`` (``|a|^2 <= 2 s^2``).  ``w`` is the number of pupil pixels
    each parameter drives (1 without symmetry), so the objective is the total
    pupil transmission.  ``norm`` is the peak of the direct (no-FPM) PSF of
    the fully open pupil.  For a polychromatic model the constraint rows are
    stacked over wavelength, each normalized by its own direct peak.

    Construction costs one adjoint propagation per dark-hole pixel and
    wavelength.  The LP matrix ``A_ub`` is dense, real, shape ``(4 m, n)`` with
    ``m`` the dark-hole pixel count summed over wavelengths, and lives on the
    active prysm backend.

    Subclasses implement :meth:`_solve`; see :class:`InteriorPoint`,
    :class:`Simplex` and :class:`HiGHS`.

    Parameters
    ----------
    coronagraph : Coronagraph
        Model whose ``pupil`` is optimized.  The pupil must be an
        amplitude-mode :class:`~dygdug.coropt.VariablePupil` (any symmetry);
        phase apodization is not linear in the parameters.  The FPM and Lyot
        stop are held fixed at their current state.
    dark_hole : ndarray of bool
        Focal-plane mask of constrained pixels, the shape of
        ``coronagraph.forward(...)``.  For a symmetric pupil the field is
        symmetric too, so constraining one half or quadrant of the dark hole
        (axis row/column included) is enough and shrinks the LP.
    contrast : float or sequence of float
        Normalized intensity ceiling, scalar or one per wavelength.
    wvl : float or sequence of float, optional
        Wavelength(s).  Defaults to the wavelengths of a
        :class:`~dygdug.models.PolychromaticExecutor`; required otherwise.
    include_fpm : bool, optional
        Propagate through the focal-plane mask (default True).
    objective : ndarray, optional
        Weights ``w`` to maximize, length ``n_params``.  Default: total pupil
        transmission, as above.
    lower_bounds, upper_bounds : float or ndarray, optional
        Box on the pupil amplitude, default ``[0, 1]``.
    tol : float, optional
        Solver tolerance; see the subclass's solver function.
        ``None`` uses the subclass default.
    max_iter : int, optional
        Solver iteration cap.  ``None`` uses the subclass default.
    verbose : bool, optional
        Print the build timing and the solver log.

    Attributes
    ----------
    A_ub, b_ub, c : ndarray
        The assembled LP, ``minimize c^T x  s.t.  A_ub x <= b_ub``.
    normalization : ndarray
        Direct (no-FPM) PSF peak of the open pupil, one per wavelength.
    multiplicity : ndarray
        Pupil pixels driven by each parameter (4/2/1 for quadrant symmetry).
    symmetry_error : float or None
        Relative mirror asymmetry of the field for a symmetric pupil (a
        warning is raised if it is not ~0); ``None`` without symmetry.
    x : ndarray or None
        Most recent solution (``None`` before :meth:`solve`).
    result : LPResult or None
        Most recent solver result.
    """

    #: Tolerance used when ``tol`` is None.
    default_tol = None
    #: Iteration cap used when ``max_iter`` is None.
    default_max_iter = None

    def __init__(
        self,
        coronagraph: Coronagraph,
        dark_hole,
        contrast,
        wvl=None,
        include_fpm=True,
        objective=None,
        lower_bounds=0.0,
        upper_bounds=1.0,
        tol=None,
        max_iter=None,
        verbose=False,
    ):
        self.coro = coronagraph
        self.pupil = coronagraph.pupil
        self.include_fpm = include_fpm
        self.tol = self.default_tol if tol is None else tol
        self.max_iter = self.default_max_iter if max_iter is None else max_iter
        self.verbose = verbose
        self.x = None
        self.result = None

        pupil = self.pupil
        if not (hasattr(pupil, "update") and hasattr(pupil, "n_params")):
            raise TypeError("coronagraph.pupil must be a VariablePupil")
        if getattr(pupil, "mode", "amplitude") != "amplitude":
            raise ValueError(
                "LinearOptimizer needs an amplitude-mode pupil; the field is "
                "not linear in phase"
            )
        self.n_params = int(pupil.n_params)
        self._pupil_idx = getattr(
            pupil, "_mask_idx", np.flatnonzero(np.asarray(pupil.mask).ravel())
        )

        # Wavelengths and per-wavelength contrast.
        if wvl is None:
            if not coronagraph.is_polychromatic:
                raise ValueError("wvl is required for a monochromatic executor")
            wvl = coronagraph.executor.wavelengths
        self.wvl = [float(w) for w in onp.atleast_1d(onp.asarray(wvl, dtype=float))]
        contrast = onp.atleast_1d(onp.asarray(contrast, dtype=float))
        if contrast.size == 1:
            contrast = onp.full(len(self.wvl), float(contrast[0]))
        if contrast.size != len(self.wvl):
            raise ValueError(
                f"got {contrast.size} contrasts for {len(self.wvl)} wavelengths"
            )
        if onp.any(contrast <= 0):
            raise ValueError("contrast must be positive")

        # Keep every persistent array on the active backend (no-op on CPU).
        sync_coronagraph(coronagraph, self.wvl)

        self.dark_hole = np.asarray(asbackend(dark_hole)).astype(bool)
        self._dh_idx = np.flatnonzero(self.dark_hole.ravel())
        if self._dh_idx.size == 0:
            raise ValueError("dark_hole must select at least one pixel")

        self.lower_bounds = lower_bounds
        self.upper_bounds = upper_bounds

        # Pupil pixels per parameter: fold of a map of ones.
        if hasattr(pupil, "fold"):
            self.multiplicity = pupil.fold(np.ones(pupil.data.shape, dtype=float))
        else:
            self.multiplicity = np.ones(self.n_params, dtype=float)
        w = self.multiplicity if objective is None else asbackend(objective)
        w = np.asarray(w, dtype=float).ravel()
        if w.size != self.n_params:
            raise ValueError(f"objective has length {w.size}, expected {self.n_params}")
        self.c = -w

        if getattr(pupil, "symmetry", None) is not None:
            self.symmetry_error = self._check_symmetry()
        else:
            self.symmetry_error = None

        self._build(contrast)

    # ------------------------------------------------------------------
    # LP assembly
    # ------------------------------------------------------------------

    def _check_symmetry(self, rtol=1e-10):
        """Check that a symmetric pupil gives a symmetric dark-hole field.

        Pupil symmetry only shrinks the LP correctly when every plane of the
        model mirrors about the optical axis (index ``N // 2``).  On an even
        grid the first row/column of each plane has no mirror partner, so a
        focal-plane mask or Lyot stop that transmits there breaks the
        symmetry: the unconstrained half/quadrant of the dark hole is then
        not controlled by the constrained one.  Propagates one random
        symmetric pupil per wavelength and warns if the coronagraphic field
        is not mirror-symmetric.

        Returns
        -------
        float
            Largest relative asymmetry of the field over wavelengths.
        """
        pupil = self.pupil
        saved = pupil.data.copy()
        rng = onp.random.default_rng(0)
        axes = (1,) if pupil.symmetry == "mirror" else (0, 1)
        worst = 0.0
        try:
            pupil.update(asbackend(rng.uniform(0.25, 0.75, self.n_params)))
            for wvl in self.wvl:
                E = asnumpy(self.coro.forward(wvl, include_fpm=self.include_fpm))
                for axis in axes:
                    N = E.shape[axis]
                    c = N // 2
                    lo = 2 * c - N + 1
                    sel = [slice(None), slice(None)]
                    sel[axis] = slice(lo, N)
                    part = E[tuple(sel)]
                    err = onp.max(onp.abs(part - onp.flip(part, axis=axis)))
                    worst = max(worst, float(err / onp.max(onp.abs(part))))
        finally:
            pupil.data[...] = saved
        if worst > rtol:
            warnings.warn(
                f"pupil symmetry {pupil.symmetry!r} is not preserved by the "
                f"model (field asymmetry {worst:.1e}); the LP constrains only "
                "part of the dark hole, so the design may violate the contrast "
                "elsewhere.  Usual cause: on an even grid, the focal-plane mask "
                "or Lyot stop transmits on the first row/column, which has no "
                "mirror partner.  Zero it or enlarge the grid.",
                stacklevel=3,
            )
        return worst

    def _gather(self, arr):
        """Full-pupil map to parameter space, summing mirrored copies."""
        if hasattr(self.pupil, "fold"):
            return self.pupil.fold(arr)
        return arr.ravel()[self._pupil_idx]

    def _build(self, contrast):
        """Assemble ``A_ub`` and the offset part of ``b_ub``."""
        t0 = perf_counter()
        pupil, coro = self.pupil, self.coro
        n, m = self.n_params, int(self._dh_idx.size)
        n_wvl = len(self.wvl)
        saved = pupil.data.copy()

        try:
            # Field with x = 0 (frozen pixels only), and the direct peak of
            # the fully open pupil, per wavelength.
            offsets, self.normalization = [], onp.empty(n_wvl)
            pupil.update(np.zeros(n))
            for iw, wvl in enumerate(self.wvl):
                E0 = coro.forward(wvl, include_fpm=self.include_fpm)
                if E0.shape != self.dark_hole.shape:
                    raise ValueError(
                        f"dark_hole has shape {self.dark_hole.shape}, the "
                        f"focal plane is {E0.shape}"
                    )
                offsets.append(E0.ravel()[self._dh_idx].copy())
            pupil.update(np.ones(n))
            for iw, wvl in enumerate(self.wvl):
                Ed = coro.forward(wvl, include_fpm=False)
                self.normalization[iw] = float(np.max(np.abs(Ed) ** 2))

            # Rows of the Jacobian dE_k/dx: the adjoint of a unit seed at
            # dark-hole pixel k is conj(row k), summed over mirrored copies.
            # Blocks per wavelength: [Re; -Re; Im; -Im].
            A_ub = np.empty((4 * m * n_wvl, n), dtype=float)
            b_off = np.empty(4 * m * n_wvl, dtype=float)
            for iw, wvl in enumerate(self.wvl):
                rn = 1.0 / onp.sqrt(self.normalization[iw])
                Ebar = np.zeros(self.dark_hole.shape, dtype=complex)
                base = 4 * m * iw
                for k, i in enumerate(self._dh_idx.tolist()):
                    Ebar.ravel()[i] = 1.0
                    coro.reverse(Ebar, wvl, include_fpm=self.include_fpm)
                    row = np.conj(self._gather(coro.adjoint_at_entrance_pupil)) * rn
                    A_ub[base + k] = row.real
                    A_ub[base + 2 * m + k] = row.imag
                    Ebar.ravel()[i] = 0.0
                A_ub[base + m:base + 2 * m] = -A_ub[base:base + m]
                A_ub[base + 3 * m:base + 4 * m] = -A_ub[base + 2 * m:base + 3 * m]
                bo = offsets[iw] * rn
                b_off[base:base + 4 * m] = np.concatenate(
                    [-bo.real, bo.real, -bo.imag, bo.imag]
                )
        finally:
            pupil.data[...] = saved

        self.A_ub = A_ub
        self._b_offset = b_off
        self._m = m
        self.set_contrast(contrast)
        if self.verbose:
            print(
                f"LP built: {A_ub.shape[0]} rows x {A_ub.shape[1]} cols "
                f"({A_ub.nbytes / 1e6:.0f} MB), {m * n_wvl} adjoint propagations "
                f"in {perf_counter() - t0:.1f} s"
            )

    def set_contrast(self, contrast):
        """Change the contrast ceiling without rebuilding the Jacobian.

        Only ``b_ub`` depends on the contrast, so this is cheap.

        Parameters
        ----------
        contrast : float or sequence of float
            Scalar or one value per wavelength.
        """
        contrast = onp.atleast_1d(onp.asarray(contrast, dtype=float))
        if contrast.size == 1:
            contrast = onp.full(len(self.wvl), float(contrast[0]))
        if contrast.size != len(self.wvl):
            raise ValueError(
                f"got {contrast.size} contrasts for {len(self.wvl)} wavelengths"
            )
        if onp.any(contrast <= 0):
            raise ValueError("contrast must be positive")
        self.contrast = contrast
        s = asbackend(onp.repeat(onp.sqrt(contrast / 2), 4 * self._m))
        self._row_budget = s
        self.b_ub = self._b_offset + s

    # ------------------------------------------------------------------
    # Solving and evaluation
    # ------------------------------------------------------------------

    def _solve(self, x0):
        raise NotImplementedError

    def solve(self, x0=None):
        """Solve the LP, store the result, and load it into the pupil.

        Parameters
        ----------
        x0 : ndarray, optional
            Initial point, length ``n_params``; see the subclass solver.

        Returns
        -------
        LPResult
            Also stored as ``self.result``; ``self.x`` holds ``result.x``.
            ``coronagraph.pupil`` is updated with the solution.
        """
        if x0 is not None:
            x0 = np.asarray(asbackend(x0), dtype=float).ravel()
            if x0.size != self.n_params:
                raise ValueError(f"x0 has length {x0.size}, expected {self.n_params}")
        t0 = perf_counter()
        res = self._solve(x0)
        if self.verbose:
            print(
                f"solve: {perf_counter() - t0:.1f} s, {res.iterations} iterations, "
                f"status {res.status} ({res.message})"
            )
        self.result = res
        self.x = res.x
        if bool(np.all(np.isfinite(res.x))):
            self.pupil.update(res.x)
        return res

    def throughput(self, x=None):
        """Mean pupil transmission over the optimizable pixels.

        Counts each parameter once per pupil pixel it drives.  Defaults to
        the stored solution.
        """
        x = self._resolve_x(x)
        return float(self.multiplicity @ x) / float(np.sum(self.multiplicity))

    def predicted_field(self, x=None):
        """Normalized dark-hole field ``(A x + b) / sqrt(norm)`` from the LP.

        Returns an array of shape ``(n_wvl, m)``; no propagation is run.
        """
        x = self._resolve_x(x)
        m, n_wvl = self._m, len(self.wvl)
        A = self.A_ub.reshape(n_wvl, 4, m, -1)
        b = self._b_offset.reshape(n_wvl, 4, m)
        re = A[:, 0] @ x - b[:, 0]
        im = A[:, 2] @ x - b[:, 2]
        return re + 1j * im

    def dark_hole_intensity(self, x=None):
        """Normalized dark-hole intensity from the full propagator.

        Loads ``x`` (default: the stored solution) into the pupil and
        propagates.  Returns an array of shape ``(n_wvl, m)``.
        """
        x = self._resolve_x(x)
        self.pupil.update(x)
        out = []
        for iw, wvl in enumerate(self.wvl):
            E = self.coro.forward(wvl, include_fpm=self.include_fpm)
            out.append(np.abs(E.ravel()[self._dh_idx]) ** 2 / float(self.normalization[iw]))
        return np.stack(out)

    def _resolve_x(self, x):
        if x is None:
            if self.x is None:
                raise ValueError("no solution yet; call solve() or pass x")
            x = self.x
        x = np.asarray(asbackend(x), dtype=float).ravel()
        if x.size != self.n_params:
            raise ValueError(f"x has length {x.size}, expected {self.n_params}")
        return x


class InteriorPoint(LinearOptimizer):
    """:class:`LinearOptimizer` solved with the native interior-point
    :func:`linprog_interior` on the active prysm backend (CPU or GPU).

    Converges to the analytic center of the optimal face; see the module
    notes on fractional pixels.
    """

    default_tol = 1e-8
    default_max_iter = 100

    def _solve(self, x0):
        return linprog_interior(
            self.c,
            self.A_ub,
            self.b_ub,
            lower_bounds=self.lower_bounds,
            upper_bounds=self.upper_bounds,
            x0=x0,
            tol=self.tol,
            max_iter=self.max_iter,
            verbose=self.verbose,
        )


class _RowScaledSimplex(LinearOptimizer):
    """Shared row scaling for the simplex solvers.

    Simplex feasibility tolerances are absolute, and the field amplitudes in
    ``A_ub`` are tiny (``~sqrt(contrast)``).  Each row is divided by its
    amplitude budget ``s`` before the solve, so ``tol`` is relative to the
    budget: a constraint may be exceeded by at most a fraction ``tol`` of
    ``s``.  The returned duals and residuals refer to the unscaled
    ``A_ub`` / ``b_ub``.  ``x0`` is ignored.
    """

    _solver = None

    def _solve(self, x0):
        scale = 1.0 / self._row_budget
        kwargs = dict(
            lower_bounds=self.lower_bounds,
            upper_bounds=self.upper_bounds,
            x0=x0,
            max_iter=self.max_iter,
            verbose=self.verbose,
        )
        if self.tol is not None:
            kwargs["tol"] = self.tol
        res = type(self)._solver(
            self.c, self.A_ub * scale[:, None], self.b_ub * scale, **kwargs
        )
        # Undo the row scaling: y_unscaled = y_scaled / s.
        viol = float(np.max(np.maximum(self.A_ub @ res.x - self.b_ub, 0.0)))
        return res._replace(y=res.y * scale, primal_residual=viol)


class Simplex(_RowScaledSimplex):
    """:class:`LinearOptimizer` solved with the native dual simplex
    :func:`linprog_simplex` on the active prysm backend (CPU or GPU).

    Returns a vertex of the optimal face.  Rows are scaled to unit budget
    before the solve (see :class:`_RowScaledSimplex`), so ``tol`` (default
    1e-9) is a fraction of the amplitude budget.
    """

    _solver = staticmethod(linprog_simplex)
    default_tol = 1e-9


class HiGHS(_RowScaledSimplex):
    """:class:`LinearOptimizer` solved with the HiGHS dual simplex in scipy
    (:func:`linprog_highs`, CPU only).

    Returns a vertex of the optimal face.  Rows are scaled to unit budget
    before the solve (see :class:`_RowScaledSimplex`); ``tol=None`` keeps
    the HiGHS default of 1e-7 of the budget.
    """

    _solver = staticmethod(linprog_highs)
    default_tol = None
