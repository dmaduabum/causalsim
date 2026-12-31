"""Simulation-based power analysis."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd


def _one_rep(args):
    simulator, estimator, child_seed, alpha = args
    df = simulator.generate(seed=np.random.default_rng(child_seed))
    res = estimator(df)
    if isinstance(res, dict):
        est, p = res.get("estimate", np.nan), res.get("p_value", np.nan)
    else:
        est, p = res
    return float(est), float(p)


def power_analysis(simulator, estimator, n_sims=500, alpha=0.05, seed=None,
                   n_jobs=1, truth=None):
    """Estimate power, bias and the spread of an estimator by repeated simulation.

    Parameters
    ----------
    simulator : MixedSimulator or PanelSimulator
        Anything with a ``generate(seed=...)`` method.
    estimator : callable
        ``estimator(df)`` returning ``(estimate, p_value)`` or a dict with
        keys ``"estimate"`` and ``"p_value"``.
    n_sims : int
    alpha : float
        Significance level.
    seed : int, optional
        Replications get independent child seeds, so results are
        reproducible whether or not they run in parallel.
    n_jobs : int
        Number of worker processes. With more than one, the simulator and
        estimator must be picklable (top-level functions, no lambdas).
    truth : float, optional
        True effect, used to report bias and RMSE.

    Returns
    -------
    dict with ``power``, ``mean_estimate``, ``sd_estimate``, ``bias`` and
    ``rmse`` (when ``truth`` is given), and ``draws`` (a DataFrame of every
    replication's estimate and p-value).
    """
    if n_sims < 1:
        raise ValueError("n_sims must be positive.")
    if isinstance(seed, np.random.Generator):
        seed = int(seed.integers(2**63))
    seeds = np.random.SeedSequence(seed).spawn(n_sims)
    jobs = [(simulator, estimator, s, alpha) for s in seeds]
    if n_jobs == 1:
        results = [_one_rep(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            results = list(ex.map(_one_rep, jobs, chunksize=max(1, n_sims // (4 * n_jobs))))
    draws = pd.DataFrame(results, columns=["estimate", "p_value"])
    out = {
        "power": float((draws["p_value"] < alpha).mean()),
        "mean_estimate": float(draws["estimate"].mean()),
        "sd_estimate": float(draws["estimate"].std(ddof=1)) if n_sims > 1 else float("nan"),
        "n_sims": n_sims,
        "draws": draws,
    }
    if truth is not None:
        out["bias"] = out["mean_estimate"] - truth
        out["rmse"] = float(np.sqrt(((draws["estimate"] - truth) ** 2).mean()))
    return out
