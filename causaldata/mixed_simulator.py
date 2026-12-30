"""Cross-sectional simulator: correlated mixed-type covariates, treatments,
outcomes with known effects, and missing data."""

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm

from ._utils import (
    calibrate_intercept,
    check_coef_names,
    ensure_correlation,
    make_rng,
)
from .missing import MissingnessSpec, apply_missingness


class MixedSimulator:
    """Simulate correlated mixed-type data with a Gaussian copula, plus
    treatments and outcomes whose true causal effects are known.

    Variables are built in the order you add them:

    1. Covariates (``add_continuous``, ``add_binary``, ``add_ordinal``) are
       drawn jointly through a Gaussian copula. ``set_correlation`` sets the
       correlation of the *latent* normals; the observed correlation of a
       binary or ordinal variable will be smaller in magnitude.
    2. Treatments (``add_treatment``) are Bernoulli draws whose propensity can
       depend on earlier variables.
    3. Outcomes (``add_outcome``) depend on earlier variables and on a
       treatment, with a constant or heterogeneous treatment effect.
    4. Derived variables (``add_derived``) are any function of earlier columns.
    5. Missingness (``add_missingness``) is applied last.

    In coefficient dictionaries, continuous covariates enter in standard-
    deviation units, ``(x - mean) / std``; binary covariates and treatments
    as 0/1; ordinal covariates as their level index (0, 1, 2, ...); derived
    variables as their raw values.

    After ``generate()``, ``sim.truth`` holds the propensities, potential
    outcomes, individual effects and the true ATE and ATT for each outcome.

    Examples
    --------
    >>> from causaldata import MixedSimulator
    >>> sim = (MixedSimulator(n=1000)
    ...        .add_continuous("age", mean=40, std=10)
    ...        .add_binary("female", prob=0.5)
    ...        .add_treatment("treated", coef={"age": 0.5}, prob=0.3)
    ...        .add_outcome("y", treatment="treated", effect=2.0,
    ...                     coef={"age": 1.0, "female": -0.5}))
    >>> data = sim.generate(seed=42)
    >>> round(sim.truth["y"]["ate"], 2)
    2.0
    """

    def __init__(self, n=1000):
        n = int(n)
        if n < 1:
            raise ValueError("n must be a positive integer.")
        self.n = n
        self.variables = []      # copula covariate specs
        self.var_names = []      # copula covariate names, in order
        self.var_index = {}
        self.corr = None
        self._steps = []         # treatments, outcomes, derived, in order
        self._missing = []
        self.truth = None

    # ------------------------------------------------------------------
    # Covariates (Gaussian copula)
    # ------------------------------------------------------------------
    def add_continuous(self, name, mean=0, std=1, min_val=None, max_val=None):
        """Add a Normal(mean, std) covariate, optionally clipped to [min_val, max_val]."""
        if std <= 0:
            raise ValueError("std must be positive.")
        if min_val is not None and max_val is not None and min_val >= max_val:
            raise ValueError("min_val must be below max_val.")
        spec = {
            "type": "continuous",
            "mean": float(mean),
            "std": float(std),
            "min_val": float(min_val) if min_val is not None else None,
            "max_val": float(max_val) if max_val is not None else None,
        }
        self._register(name, spec)
        return self

    def add_binary(self, name, prob=0.5):
        """Add a Bernoulli(prob) covariate."""
        if not (0 < prob < 1):
            raise ValueError("Binary prob must be in (0, 1).")
        self._register(name, {"type": "binary", "prob": float(prob)})
        return self

    def add_ordinal(self, name, levels, probs):
        """Add an ordinal covariate with the given level labels and probabilities."""
        levels = list(levels)
        probs = np.asarray(probs, dtype=float)
        if len(levels) != len(probs):
            raise ValueError("levels and probs must have the same length.")
        if len(levels) < 2:
            raise ValueError("An ordinal variable needs at least two levels.")
        if np.any(probs <= 0):
            raise ValueError("Ordinal probs must all be positive.")
        if abs(probs.sum() - 1) > 1e-8:
            raise ValueError("Ordinal variable 'probs' must sum to 1.")
        spec = {
            "type": "ordinal",
            "levels": levels,
            "probs": probs,
            "cutpoints": np.cumsum(probs)[:-1],
        }
        self._register(name, spec)
        return self

    def set_correlation(self, var1, var2, rho):
        """Set the latent (copula) correlation between two covariates."""
        if not (-1 < rho < 1):
            raise ValueError("Correlation must be in (-1, 1).")
        for v in (var1, var2):
            if v not in self.var_index:
                raise ValueError(
                    f"'{v}' is not a covariate. Correlations can only be set "
                    "between variables added with add_continuous, add_binary "
                    "or add_ordinal."
                )
        if var1 == var2:
            raise ValueError("Cannot set the correlation of a variable with itself.")
        i, j = self.var_index[var1], self.var_index[var2]
        self.corr[i, j] = self.corr[j, i] = rho
        return self

    def set_correlation_matrix(self, matrix):
        """Set the full latent correlation matrix (order = order covariates were added)."""
        m = np.asarray(matrix, dtype=float)
        k = len(self.variables)
        if m.shape != (k, k):
            raise ValueError(f"Matrix must be {k}x{k}.")
        if not np.allclose(m, m.T) or not np.allclose(np.diag(m), 1):
            raise ValueError("Matrix must be symmetric with ones on the diagonal.")
        self.corr = m.copy()
        return self

    def effective_correlation(self):
        """The latent correlation matrix actually used (repaired if needed)."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fixed = ensure_correlation(self.corr, fix=True)
        return pd.DataFrame(fixed, index=self.var_names, columns=self.var_names)

    # ------------------------------------------------------------------
    # Treatments, outcomes, derived variables
    # ------------------------------------------------------------------
    def add_treatment(self, name, coef=None, intercept=None, prob=None):
        """Add a binary treatment with logistic propensity.

        Parameters
        ----------
        name : str
        coef : dict, optional
            ``{variable: coefficient}`` on the log-odds scale. Leave empty for
            a completely randomized treatment.
        intercept : float, optional
            Log-odds intercept. Give either ``intercept`` or ``prob``.
        prob : float, optional
            Target share treated; the intercept is calibrated to hit it.
            Defaults to 0.5 when neither is given.
        """
        coef = dict(coef or {})
        check_coef_names(coef, self._all_names(), f"Treatment '{name}'")
        if intercept is not None and prob is not None:
            raise ValueError("Give either intercept or prob, not both.")
        if intercept is None and prob is None:
            prob = 0.5
        if prob is not None and not 0 < prob < 1:
            raise ValueError("prob must be in (0, 1).")
        self._add_step(name, {"kind": "treatment", "coef": coef,
                              "intercept": intercept, "prob": prob})
        return self

    def add_outcome(self, name, treatment=None, effect=0.0, coef=None,
                    effect_modifiers=None, intercept=0.0, noise_std=1.0,
                    kind="continuous"):
        """Add an outcome with a known treatment effect.

        Parameters
        ----------
        name : str
        treatment : str, optional
            Name of a treatment added earlier. ``None`` gives an outcome with
            no treatment (useful as a pre-treatment covariate).
        effect : float
            Baseline treatment effect: on the outcome's scale for continuous
            outcomes, on the log-odds scale for binary ones.
        coef : dict, optional
            ``{variable: coefficient}`` for the untreated outcome.
        effect_modifiers : dict, optional
            ``{variable: coefficient}``: the individual effect is
            ``effect + sum(coef * x)``, giving heterogeneous effects.
        intercept : float
        noise_std : float
            Standard deviation of Normal noise (continuous outcomes only).
        kind : {"continuous", "binary"}
        """
        coef = dict(coef or {})
        mods = dict(effect_modifiers or {})
        avail = self._all_names()
        check_coef_names(coef, avail, f"Outcome '{name}'")
        check_coef_names(mods, avail, f"Effect modifiers of '{name}'")
        if treatment is not None:
            if self._step_kind(treatment) != "treatment":
                raise ValueError(f"'{treatment}' is not a treatment added earlier.")
            if treatment in coef:
                raise ValueError("Put the treatment effect in `effect`, not `coef`.")
        elif effect or mods:
            raise ValueError("effect and effect_modifiers need a treatment.")
        if kind not in ("continuous", "binary"):
            raise ValueError("kind must be 'continuous' or 'binary'.")
        if noise_std < 0:
            raise ValueError("noise_std must be non-negative.")
        self._add_step(name, {"kind": "outcome", "treatment": treatment,
                              "effect": float(effect), "coef": coef,
                              "mods": mods, "intercept": float(intercept),
                              "noise_std": float(noise_std), "type": kind})
        return self

    def add_derived(self, name, func):
        """Add a column computed from earlier columns: ``func(df) -> array-like``.

        The function receives the data generated so far (before missingness)
        and the simulator's random Generator: ``func(df, rng)`` if it accepts
        two arguments, else ``func(df)``.
        """
        if not callable(func):
            raise ValueError("func must be callable.")
        self._add_step(name, {"kind": "derived", "func": func})
        return self

    def add_missingness(self, var, rate, mechanism="MCAR", depends_on=None,
                        strength=1.0):
        """Make values of ``var`` missing.

        Parameters
        ----------
        var : str
            Column to blank out (not a treatment).
        rate : float
            Expected share of missing values, in (0, 1).
        mechanism : {"MCAR", "MAR", "MNAR"}
            MCAR: completely at random. MAR: probability depends on the
            (fully observed) variables in ``depends_on``. MNAR: probability
            depends on ``var``'s own value.
        depends_on : str or list of str
            Required for MAR.
        strength : float
            Log-odds change in missingness per SD of the driving variable(s).
            Negative values make low values more likely to be missing.
        """
        if var not in self._all_names():
            raise ValueError(f"Unknown variable '{var}'.")
        if self._step_kind(var) == "treatment":
            raise ValueError("Treatments cannot be made missing.")
        spec = MissingnessSpec(var, rate, mechanism, depends_on, strength)
        check_coef_names(spec.depends_on, self._all_names(),
                         f"Missingness of '{var}'")
        if var in {m.var for m in self._missing}:
            raise ValueError(f"Missingness for '{var}' is already set.")
        self._missing.append(spec)
        return self

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def generate(self, seed=None, include_truth=False):
        """Generate the data.

        Parameters
        ----------
        seed : int or numpy.random.Generator, optional
        include_truth : bool
            Also add columns with propensities (``<treatment>_propensity``),
            potential outcomes (``<outcome>_y0``, ``<outcome>_y1``) and
            individual effects (``<outcome>_tau``).

        Returns
        -------
        pandas.DataFrame
        """
        if not self.variables and not self._steps:
            raise ValueError("No variables added. Add variables before generating.")
        rng = make_rng(seed)
        out = {}
        numeric = {}   # each column's value as it enters linear predictors

        if self.variables:
            corr = ensure_correlation(self.corr, fix=True)
            Z = rng.multivariate_normal(np.zeros(len(self.variables)), corr,
                                        size=self.n, method="cholesky")
            U = norm.cdf(Z)
            for idx, spec in enumerate(self.variables):
                name = self.var_names[idx]
                vals, num = self._transform(spec, U[:, idx])
                out[name], numeric[name] = vals, num

        truth = {}
        for name, step in self._steps:
            kind = step["kind"]
            if kind == "treatment":
                lp = self._linear(step["coef"], numeric)
                a = step["intercept"]
                if a is None:
                    a = (np.log(step["prob"] / (1 - step["prob"])) if not step["coef"]
                         else calibrate_intercept(lp, step["prob"]))
                p = expit(a + lp)
                d = (rng.random(self.n) < p).astype(int)
                out[name], numeric[name] = d, d.astype(float)
                truth[name] = {"propensity": p, "intercept": a}
            elif kind == "outcome":
                y, info = self._outcome(step, numeric, rng)
                out[name], numeric[name] = y, y.astype(float)
                if info is not None:
                    truth[name] = info
            else:  # derived
                df_so_far = pd.DataFrame(out)
                func = step["func"]
                try:
                    vals = func(df_so_far, rng)
                except TypeError:
                    vals = func(df_so_far)
                vals = np.asarray(vals)
                if vals.shape != (self.n,):
                    raise ValueError(f"Derived '{name}' must return {self.n} values.")
                out[name] = vals
                numeric[name] = vals.astype(float) if vals.dtype.kind in "biuf" else None

        df = pd.DataFrame(out)
        if self._missing:
            df = apply_missingness(df, numeric, self._missing, rng)

        if include_truth:
            for name, info in truth.items():
                if "propensity" in info:
                    df[f"{name}_propensity"] = info["propensity"]
                else:
                    df[f"{name}_y0"] = info["y0"]
                    df[f"{name}_y1"] = info["y1"]
                    df[f"{name}_tau"] = info["tau"]
        self.truth = truth
        self._last_numeric = numeric
        return df

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------
    def summary(self):
        """Print a summary of the simulator configuration."""
        print(f"MixedSimulator with {self.n} observations")
        print(f"\nCovariates ({len(self.variables)}):")
        for name, spec in zip(self.var_names, self.variables):
            t = spec["type"]
            if t == "continuous":
                bounds = ""
                if spec["min_val"] is not None or spec["max_val"] is not None:
                    bounds = f" [min={spec['min_val']}, max={spec['max_val']}]"
                print(f"  {name}: Normal(mean={spec['mean']}, sd={spec['std']}){bounds}")
            elif t == "binary":
                print(f"  {name}: Binary(p={spec['prob']})")
            else:
                print(f"  {name}: Ordinal{spec['levels']}")
        for name, step in self._steps:
            if step["kind"] == "treatment":
                target = step["prob"] if step["prob"] is not None else "from intercept"
                print(f"  {name}: Treatment(share treated={target}, depends on {list(step['coef']) or 'nothing'})")
            elif step["kind"] == "outcome":
                print(f"  {name}: {step['type'].title()} outcome(treatment={step['treatment']}, "
                      f"effect={step['effect']}, modifiers={list(step['mods']) or 'none'})")
            else:
                print(f"  {name}: Derived")
        for m in self._missing:
            print(f"  missing: {m.var} {m.rate:.0%} {m.mechanism}")
        if self.variables:
            print("\nLatent correlation matrix:")
            print(pd.DataFrame(self.corr, index=self.var_names,
                               columns=self.var_names).round(2))

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _all_names(self):
        return self.var_names + [n for n, _ in self._steps]

    def _step_kind(self, name):
        for n, s in self._steps:
            if n == name:
                return s["kind"]
        return None

    def _check_new_name(self, name):
        if not isinstance(name, str) or not name:
            raise ValueError("Variable names must be non-empty strings.")
        if name in self._all_names():
            raise ValueError(f"Variable '{name}' already exists.")

    def _register(self, name, spec):
        self._check_new_name(name)
        if self._steps:
            raise ValueError(
                "Add all covariates before treatments, outcomes and derived variables."
            )
        self.var_index[name] = len(self.variables)
        self.var_names.append(name)
        self.variables.append(spec)
        k = len(self.variables)
        new = np.eye(k)
        if self.corr is not None:
            new[:-1, :-1] = self.corr
        self.corr = new

    def _add_step(self, name, step):
        self._check_new_name(name)
        self._steps.append((name, step))

    @staticmethod
    def _transform(spec, u):
        t = spec["type"]
        if t == "continuous":
            vals = spec["mean"] + spec["std"] * norm.ppf(u)
            if spec["min_val"] is not None:
                vals = np.maximum(vals, spec["min_val"])
            if spec["max_val"] is not None:
                vals = np.minimum(vals, spec["max_val"])
            return vals, (vals - spec["mean"]) / spec["std"]
        if t == "binary":
            vals = (u < spec["prob"]).astype(int)
            return vals, vals.astype(float)
        idx = np.digitize(u, spec["cutpoints"])
        return np.array(spec["levels"], dtype=object)[idx], idx.astype(float)

    def _linear(self, coef, numeric):
        lp = np.zeros(self.n)
        for var, b in coef.items():
            x = numeric.get(var)
            if x is None:
                raise ValueError(f"'{var}' is not numeric and cannot be used in a coefficient.")
            lp = lp + b * x
        return lp

    def _outcome(self, step, numeric, rng):
        base = step["intercept"] + self._linear(step["coef"], numeric)
        trt = step["treatment"]
        tau_lin = (step["effect"] + self._linear(step["mods"], numeric)
                   if trt is not None else np.zeros(self.n))
        if step["type"] == "continuous":
            noise = rng.normal(0, step["noise_std"], self.n) if step["noise_std"] else 0.0
            y0 = base + noise
            y1 = y0 + tau_lin
            tau = tau_lin
        else:
            p0, p1 = expit(base), expit(base + tau_lin)
            u = rng.random(self.n)
            y0, y1 = (u < p0).astype(int), (u < p1).astype(int)
            tau = p1 - p0  # risk difference
        if trt is None:
            return y0, None
        d = numeric[trt].astype(int)
        y = np.where(d == 1, y1, y0)
        treated = d == 1
        info = {
            "treatment": trt,
            "y0": y0, "y1": y1, "tau": tau,
            "ate": float(tau.mean()),
            "att": float(tau[treated].mean()) if treated.any() else float("nan"),
            "atc": float(tau[~treated].mean()) if (~treated).any() else float("nan"),
            "scale": "difference" if step["type"] == "continuous" else "risk difference",
        }
        return y, info
