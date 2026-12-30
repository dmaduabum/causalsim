"""Small numerical helpers shared across causaldata modules."""

import warnings

import numpy as np
from scipy.special import expit


def make_rng(seed=None):
    """Return a numpy Generator. Accepts None, an int, or an existing Generator."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def nearest_correlation(corr, eps=1e-8):
    """Project a symmetric matrix onto the nearest valid correlation matrix.

    Clips negative eigenvalues to ``eps`` and rescales to a unit diagonal.
    This is the simple eigenvalue-clipping method, not Higham's algorithm,
    but it is fast and good enough for simulation inputs.
    """
    corr = (corr + corr.T) / 2
    vals, vecs = np.linalg.eigh(corr)
    vals = np.clip(vals, eps, None)
    fixed = vecs @ np.diag(vals) @ vecs.T
    d = np.sqrt(np.diag(fixed))
    fixed = fixed / np.outer(d, d)
    np.fill_diagonal(fixed, 1.0)
    return fixed


def is_positive_definite(mat):
    try:
        np.linalg.cholesky(mat)
        return True
    except np.linalg.LinAlgError:
        return False


def ensure_correlation(corr, fix=True):
    """Check ``corr`` is positive definite; repair it with a warning if ``fix``."""
    if is_positive_definite(corr):
        return corr
    if not fix:
        raise ValueError(
            "The correlation matrix is not positive definite. Some of the "
            "pairwise correlations you set are mutually inconsistent."
        )
    fixed = nearest_correlation(corr)
    worst = np.max(np.abs(fixed - corr))
    warnings.warn(
        "The correlation matrix was not positive definite, so it was replaced "
        f"by the nearest valid one (largest change {worst:.3f}). Inspect "
        "`sim.effective_correlation()` to see what was used.",
        UserWarning,
        stacklevel=3,
    )
    return fixed


def calibrate_intercept(lp, target_mean, link=expit, lo=-30.0, hi=30.0, tol=1e-10):
    """Find ``a`` so that ``mean(link(a + lp)) == target_mean`` by bisection."""
    if not 0 < target_mean < 1:
        raise ValueError("Target probability must be strictly between 0 and 1.")
    for _ in range(200):
        mid = (lo + hi) / 2
        if link(mid + lp).mean() < target_mean:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2


def check_coef_names(coef, available, what):
    missing = [k for k in coef if k not in available]
    if missing:
        raise ValueError(
            f"{what} refers to unknown variable(s) {missing}. "
            f"Available so far: {list(available)}."
        )
