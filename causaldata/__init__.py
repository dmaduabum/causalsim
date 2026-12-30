"""
causaldata: easy data simulation for causal inference
=====================================================

Simulate realistic data with known causal effects, for power analysis,
testing estimators and debugging code.

Main classes
------------
MixedSimulator : correlated mixed-type covariates (Gaussian copula),
    treatments, outcomes with known effects, and missing data.
PanelSimulator : balanced panels with block or staggered adoption and
    known dynamic effects, for difference-in-differences.

Example
-------
>>> from causaldata import MixedSimulator
>>> sim = (MixedSimulator(n=1000)
...        .add_continuous("income", mean=50000, std=15000)
...        .add_binary("female", prob=0.5)
...        .add_treatment("treated", coef={"income": 0.4}, prob=0.3)
...        .add_outcome("y", treatment="treated", effect=1.5,
...                     coef={"income": 1.0}))
>>> data = sim.generate(seed=42)
>>> sim.truth["y"]["ate"]
1.5
"""

__version__ = "0.2.0"

from .mixed_simulator import MixedSimulator
from .panel import PanelSimulator
from .power import power_analysis

__all__ = ["MixedSimulator", "PanelSimulator", "power_analysis", "__version__"]
