"""Panel simulator: units observed over time, with block or staggered adoption
and known (possibly dynamic) treatment effects. Built for testing
difference-in-differences and event-study estimators."""

import numpy as np
import pandas as pd
from scipy.special import expit

from ._utils import calibrate_intercept, check_coef_names, make_rng
from .mixed_simulator import MixedSimulator


class PanelSimulator:
    """Simulate a balanced panel in long format.

    The untreated outcome is

        y0[i, t] = intercept + alpha[i] + gamma[t] + trend * t
                   + sum_k coef_k * x[i, k] + e[i, t]

    with unit effects ``alpha``, period effects ``gamma`` and AR(1) errors
    ``e``. Once unit ``i`` is treated (absorbing), ``y = y0 + tau[i, t]``,
    where ``tau`` depends on time since adoption (``dynamic``) and optionally
    on covariates (``effect_modifiers``).

    Parallel trends holds by construction: adoption may depend on covariates
    and on ``alpha`` (``selection``), which are time-invariant, but not on
    the period shocks. To break it on purpose, add a covariate-specific
    trend with ``set_outcome(..., trend_modifiers=...)``.

    Examples
    --------
    >>> from causaldata import MixedSimulator, PanelSimulator
    >>> cov = MixedSimulator().add_continuous("size", mean=0, std=1)
    >>> panel = PanelSimulator(n_units=200, n_periods=8, covariates=cov)
    >>> _ = panel.set_treatment("staggered", treated_share=0.6,
    ...                         adoption_periods=[3, 4, 5])
    >>> _ = panel.set_outcome(dynamic=[1.0, 1.5, 2.0], coef={"size": 0.5})
    >>> df = panel.generate(seed=1)
    >>> sorted(df.columns)[:3]
    ['cohort', 'ever_treated', 'period']
    """

    def __init__(self, n_units=100, n_periods=10, covariates=None):
        if n_units < 2 or n_periods < 2:
            raise ValueError("Need at least 2 units and 2 periods.")
        self.n_units = int(n_units)
        self.n_periods = int(n_periods)
        if covariates is not None and not isinstance(covariates, MixedSimulator):
            raise ValueError("covariates must be a MixedSimulator (or None).")
        self.covariates = covariates
        self._treatment = {"design": "none"}
        self._outcome = None
        self.truth = None

    # ------------------------------------------------------------------
    def set_treatment(self, design="staggered", treated_share=0.5,
                      adoption_periods=None, adoption_probs=None,
                      selection=None):
        """Configure who gets treated and when.

        Parameters
        ----------
        design : {"block", "staggered", "none"}
            "block": every treated unit starts in the same period.
            "staggered": treated units start in one of ``adoption_periods``.
        treated_share : float
            Expected share of units ever treated (the rest are never treated).
        adoption_periods : list of int, optional
            Periods (0-indexed) in which adoption can start. Defaults to the
            middle period for "block" and the second half of the panel for
            "staggered". Period 0 is not allowed: every unit needs at least
            one untreated period.
        adoption_probs : list of float, optional
            Probability of each adoption period among treated units.
        selection : dict, optional
            ``{covariate: coef}`` on the log-odds of ever being treated.
            The special key ``"unit_effect"`` makes units with high fixed
            effects more likely to be treated.
        """
        if design not in ("block", "staggered", "none"):
            raise ValueError("design must be 'block', 'staggered' or 'none'.")
        if design == "none":
            self._treatment = {"design": "none"}
            return self
        if not 0 < treated_share <= 1:
            raise ValueError("treated_share must be in (0, 1].")
        T = self.n_periods
        if adoption_periods is None:
            adoption_periods = ([T // 2] if design == "block"
                                else list(range(T // 2, T)))
        adoption_periods = [int(p) for p in adoption_periods]
        if design == "block" and len(adoption_periods) != 1:
            raise ValueError("A block design has exactly one adoption period.")
        if any(p < 1 or p >= T for p in adoption_periods):
            raise ValueError(f"Adoption periods must be between 1 and {T - 1}.")
        if len(set(adoption_periods)) != len(adoption_periods):
            raise ValueError("Adoption periods must be distinct.")
        if adoption_probs is None:
            adoption_probs = np.full(len(adoption_periods), 1 / len(adoption_periods))
        adoption_probs = np.asarray(adoption_probs, dtype=float)
        if len(adoption_probs) != len(adoption_periods) or abs(adoption_probs.sum() - 1) > 1e-8:
            raise ValueError("adoption_probs must match adoption_periods and sum to 1.")
        selection = dict(selection or {})
        avail = (self.covariates.var_names + [n for n, _ in self.covariates._steps]
                 if self.covariates is not None else [])
        check_coef_names({k: v for k, v in selection.items() if k != "unit_effect"},
                         avail, "selection")
        self._treatment = {"design": design, "share": float(treated_share),
                           "periods": adoption_periods, "probs": adoption_probs,
                           "selection": selection}
        return self

    def set_outcome(self, name="y", effect=1.0, dynamic=None, coef=None,
                    effect_modifiers=None, intercept=0.0, unit_effect_std=1.0,
                    period_effect_std=0.5, trend=0.0, trend_modifiers=None,
                    ar=0.0, noise_std=1.0):
        """Configure the outcome.

        Parameters
        ----------
        effect : float
            Treatment effect, used for every post-adoption period when
            ``dynamic`` is not given.
        dynamic : list of float, optional
            Effect at 0, 1, 2, ... periods after adoption; the last value
            carries forward. Overrides ``effect``.
        coef : dict, optional
            Level effects of (time-invariant) covariates, in SD units.
        effect_modifiers : dict, optional
            ``{covariate: coef}`` added to every unit's effect.
        trend_modifiers : dict, optional
            ``{covariate: coef}``: covariate-specific linear time trends.
            Combined with selection on those covariates, this violates
            parallel trends on purpose.
        ar : float
            AR(1) coefficient of the idiosyncratic errors, in (-1, 1).
        """
        if not -1 < ar < 1:
            raise ValueError("ar must be in (-1, 1).")
        for v in (unit_effect_std, period_effect_std, noise_std):
            if v < 0:
                raise ValueError("Standard deviations must be non-negative.")
        dyn = None if dynamic is None else [float(v) for v in dynamic]
        if dyn is not None and not dyn:
            raise ValueError("dynamic must have at least one value.")
        coef, mods, tmods = dict(coef or {}), dict(effect_modifiers or {}), dict(trend_modifiers or {})
        avail = (self.covariates.var_names + [n for n, _ in self.covariates._steps]
                 if self.covariates is not None else [])
        for d, what in ((coef, "coef"), (mods, "effect_modifiers"), (tmods, "trend_modifiers")):
            check_coef_names(d, avail, what)
        self._outcome = {"name": name, "effect": float(effect), "dynamic": dyn,
                         "coef": coef, "mods": mods, "tmods": tmods,
                         "intercept": float(intercept), "unit_sd": float(unit_effect_std),
                         "period_sd": float(period_effect_std), "trend": float(trend),
                         "ar": float(ar), "noise_sd": float(noise_std)}
        return self

    # ------------------------------------------------------------------
    def generate(self, seed=None, include_truth=False):
        """Return a long DataFrame with one row per unit-period.

        Columns: ``unit``, ``period``, covariates, ``cohort`` (first treated
        period; NaN if never treated), ``ever_treated``, ``treated`` (the
        unit is treated in this period), and the outcome. With
        ``include_truth``, also ``<outcome>_y0`` and ``<outcome>_tau``.
        """
        if self._outcome is None:
            raise ValueError("Call set_outcome() before generate().")
        rng = make_rng(seed)
        N, T, o = self.n_units, self.n_periods, self._outcome

        if self.covariates is not None:
            saved_n = self.covariates.n
            self.covariates.n = N
            try:
                cov_df = self.covariates.generate(seed=rng)
                numeric = self.covariates._last_numeric
            finally:
                self.covariates.n = saved_n
        else:
            cov_df, numeric = pd.DataFrame(index=range(N)), {}

        def lin(coefs):
            out = np.zeros(N)
            for k, b in coefs.items():
                if numeric.get(k) is None:
                    raise ValueError(f"'{k}' is not numeric.")
                out = out + b * numeric[k]
            return out

        alpha = rng.normal(0, o["unit_sd"], N)
        gamma = rng.normal(0, o["period_sd"], T)

        # --- adoption ---
        tr = self._treatment
        cohort = np.full(N, np.nan)
        if tr["design"] != "none":
            sel = dict(tr["selection"])
            lp = sel.pop("unit_effect", 0.0) * (alpha / o["unit_sd"] if o["unit_sd"] > 0 else 0)
            lp = lp + lin(sel)
            if tr["share"] >= 1:
                ever = np.ones(N, dtype=bool)
            else:
                a = (np.log(tr["share"] / (1 - tr["share"])) if np.allclose(lp, 0)
                     else calibrate_intercept(lp, tr["share"]))
                ever = rng.random(N) < expit(a + lp)
            k = ever.sum()
            cohort[ever] = rng.choice(tr["periods"], size=k, p=tr["probs"])

        # --- outcome ---
        t = np.arange(T)
        e = np.zeros((N, T))
        shocks = rng.normal(0, o["noise_sd"], (N, T))
        e[:, 0] = shocks[:, 0] / np.sqrt(1 - o["ar"] ** 2)  # stationary start
        for s in range(1, T):
            e[:, s] = o["ar"] * e[:, s - 1] + shocks[:, s]
        unit_trend = o["trend"] + lin(o["tmods"])
        y0 = (o["intercept"] + alpha[:, None] + gamma[None, :]
              + unit_trend[:, None] * t[None, :] + lin(o["coef"])[:, None] + e)

        event_time = t[None, :] - cohort[:, None]           # NaN for never-treated
        treated = np.nan_to_num(event_time, nan=-1) >= 0
        if o["dynamic"] is None:
            path = np.full(T, o["effect"])
        else:
            dyn = o["dynamic"]
            path = np.array([dyn[min(j, len(dyn) - 1)] for j in range(T)])
        et_int = np.where(treated, np.nan_to_num(event_time, nan=0), 0).astype(int)
        tau = np.where(treated, path[et_int] + lin(o["mods"])[:, None], 0.0)
        y = y0 + tau

        # --- assemble long data ---
        df = pd.DataFrame({
            "unit": np.repeat(np.arange(N), T),
            "period": np.tile(t, N),
        })
        for c in cov_df.columns:
            df[c] = np.repeat(cov_df[c].to_numpy(), T)
        df["cohort"] = np.repeat(cohort, T)
        df["ever_treated"] = (~np.isnan(df["cohort"])).astype(int)
        df["treated"] = treated.ravel().astype(int)
        df[o["name"]] = y.ravel()
        if include_truth:
            df[f"{o['name']}_y0"] = y0.ravel()
            df[f"{o['name']}_tau"] = tau.ravel()

        self.truth = self._summarize_truth(tau, treated, cohort, event_time)
        return df

    @staticmethod
    def _summarize_truth(tau, treated, cohort, event_time):
        if not treated.any():
            return {"att": float("nan"), "att_by_event_time": {}, "att_by_cohort": {},
                    "att_by_cohort_period": {}}
        rows, cols = np.nonzero(treated)
        et = event_time[rows, cols].astype(int)
        coh = cohort[rows].astype(int)
        vals = tau[rows, cols]
        frame = pd.DataFrame({"et": et, "cohort": coh, "period": cols, "tau": vals})
        return {
            "att": float(vals.mean()),
            "att_by_event_time": frame.groupby("et")["tau"].mean().to_dict(),
            "att_by_cohort": frame.groupby("cohort")["tau"].mean().to_dict(),
            "att_by_cohort_period": frame.groupby(["cohort", "period"])["tau"].mean().to_dict(),
        }
