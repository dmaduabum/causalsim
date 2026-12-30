"""Missing-data mechanisms: MCAR, MAR and MNAR."""

from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit

from ._utils import calibrate_intercept

MECHANISMS = ("MCAR", "MAR", "MNAR")


@dataclass
class MissingnessSpec:
    var: str
    rate: float
    mechanism: str = "MCAR"
    depends_on: list = field(default_factory=list)
    strength: float = 1.0

    def __post_init__(self):
        self.mechanism = str(self.mechanism).upper()
        if self.mechanism not in MECHANISMS:
            raise ValueError(f"mechanism must be one of {MECHANISMS}.")
        if not 0 < self.rate < 1:
            raise ValueError("rate must be in (0, 1).")
        if self.depends_on is None:
            self.depends_on = []
        elif isinstance(self.depends_on, str):
            self.depends_on = [self.depends_on]
        else:
            self.depends_on = list(self.depends_on)
        if self.mechanism == "MAR":
            if not self.depends_on:
                raise ValueError("MAR missingness needs `depends_on`.")
            if self.var in self.depends_on:
                raise ValueError("Under MAR a variable cannot drive its own "
                                 "missingness; use mechanism='MNAR'.")
        elif self.depends_on:
            raise ValueError(f"`depends_on` is only used with MAR, not {self.mechanism}.")


def _standardize(x):
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def missingness_probabilities(spec, numeric, n):
    """Per-row probability that ``spec.var`` is missing."""
    if spec.mechanism == "MCAR":
        return np.full(n, spec.rate)
    drivers = spec.depends_on if spec.mechanism == "MAR" else [spec.var]
    lp = np.zeros(n)
    for v in drivers:
        x = numeric.get(v)
        if x is None:
            raise ValueError(f"Missingness cannot depend on non-numeric '{v}'.")
        lp = lp + spec.strength * _standardize(np.asarray(x, dtype=float))
    a = calibrate_intercept(lp, spec.rate)
    return expit(a + lp)


def apply_missingness(df, numeric, specs, rng):
    """Blank out values in a copy of ``df``. Probabilities use the complete
    (pre-missingness) values, so the order of specs does not matter."""
    df = df.copy()
    n = len(df)
    masks = {}
    for spec in specs:
        if spec.mechanism == "MAR":
            hit = [v for v in spec.depends_on if v in {s.var for s in specs}]
            if hit:
                raise ValueError(
                    f"MAR missingness of '{spec.var}' depends on {hit}, which "
                    "are themselves made missing; MAR drivers must be fully observed."
                )
        p = missingness_probabilities(spec, numeric, n)
        masks[spec.var] = rng.random(n) < p
    for var, mask in masks.items():
        col = df[var]
        if col.dtype.kind in "biu":
            col = col.astype("float")
        df[var] = col.mask(mask)
    return df
