"""Intervals for seed-level outcomes; paired resampling keeps the two runs together."""
import numpy as np


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total < 1 or not 0 <= successes <= total:
        raise ValueError("invalid binomial counts")
    p = successes / total
    den = 1 + z*z/total
    center = (p + z*z/(2*total)) / den
    half = z*np.sqrt(p*(1-p)/total + z*z/(4*total*total)) / den
    return max(0., float(center-half)), min(1., float(center+half))


def paired_interval(a, b, *, seed=1729, resamples=10000):
    """Mean paired delta A-B and percentile 95% CI (fixed bootstrap RNG)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or not len(a):
        raise ValueError("paired outcomes must have equal nonempty one-dimensional shapes")
    delta = a-b
    idx = np.random.default_rng(seed).integers(len(delta), size=(resamples, len(delta)))
    lo, hi = np.quantile(delta[idx].mean(1), [.025, .975])
    return dict(mean=float(delta.mean()), low=float(lo), high=float(hi),
                wins=int((delta>0).sum()), ties=int((delta==0).sum()), losses=int((delta<0).sum()))
