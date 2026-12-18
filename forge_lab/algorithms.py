"""Proposers over the discrete space. Each: propose(history, allowed, rng) -> recipe or None (nothing left)."""
from __future__ import annotations

import warnings
from typing import Protocol

import numpy as np
import optuna
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from .cases import Allowed, Case, Recipe

History = list[tuple[Recipe, float]]
COLD_START = 3  # fewer measurements than this -> random allowed recipe
optuna.logging.set_verbosity(optuna.logging.CRITICAL)


class Proposer(Protocol):
    name: str

    def propose(self, history: History, allowed: Allowed, rng: np.random.Generator) -> Recipe | None: ...


def _pick(case: Case, flat_idx: int) -> Recipe:
    return tuple(int(i) for i in case.grid[flat_idx])


def fit_gp(case: Case, history: History, kind: str = "onehot", base_history: History | None = None):
    """Matern-5/2 GP on standardised yields. Returns (predict(flat_indices)->(mean, std), best_standardised).

    Fixed random_state: the fit is a deterministic function of the history, so it is cached on the case and
    shared by every proposer and the scripted decision model within a round.
    With base_history, freeze its fitted kernel/scaler and condition on fantasy rows.
    """
    key = (kind, tuple(history), tuple(base_history) if base_history is not None else None)
    if key in case.gp_cache:
        return case.gp_cache[key]
    if len(case.gp_cache) > 4000:
        case.gp_cache.clear()
    X = case.matrix(kind)
    idx = np.array([case.index(r) for r, _ in history])
    y = np.array([v for _, v in history], dtype=float)
    scale_y = np.array([v for _, v in base_history]) if base_history is not None else y
    mu, sd = scale_y.mean(), max(scale_y.std(), 1e-6)
    ys = (y - mu) / sd
    kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=1.0, length_scale_bounds=(0.1, 20.0), nu=2.5) \
        + WhiteKernel(0.1, (1e-4, 1.0))
    if base_history is not None:
        from sklearn.base import clone
        base_predict, _ = fit_gp(case, base_history, kind)
        kernel = clone(base_predict.kernel)
    gp = GaussianProcessRegressor(kernel, n_restarts_optimizer=0 if base_history is not None else 2,
                                  optimizer=None if base_history is not None else "fmin_l_bfgs_b",
                                  random_state=0, normalize_y=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(X[idx], ys)

    def predict(flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m, s = gp.predict(X[flat], return_std=True)
        return m, np.maximum(s, 1e-9)

    predict.kernel = gp.kernel_
    case.gp_cache[key] = (predict, float((scale_y.max() - mu) / sd))
    return case.gp_cache[key]


def _argmax(scores: np.ndarray, rng: np.random.Generator) -> int:
    ties = np.flatnonzero(scores >= scores.max() - 1e-12)
    return int(rng.choice(ties))


class RandomSearch:
    name = "random"

    def __init__(self, case: Case):
        self.case = case

    def propose(self, history: History, allowed: Allowed, rng: np.random.Generator) -> Recipe | None:
        cand = self.case.candidates([r for r, _ in history], allowed)
        return _pick(self.case, int(rng.choice(cand))) if len(cand) else None


class GPProposer:
    """GP-EI (acquisition='ei') or GP-UCB (acquisition='ucb', `kappa` is mutable: the strategist can set it)."""

    def __init__(self, case: Case, acquisition: str = "ei", kappa: float = 1.96, kind: str = "onehot",
                 name: str | None = None, xi: float = 0.01):
        self.case, self.acq, self.kappa, self.kind, self.xi = case, acquisition, kappa, kind, xi
        self.name = name or f"gp-{acquisition}"

    def propose(self, history: History, allowed: Allowed, rng: np.random.Generator,
                base_history: History | None = None) -> Recipe | None:
        cand = self.case.candidates([r for r, _ in history], allowed)
        if not len(cand):
            return None
        if len(history) < COLD_START:
            return _pick(self.case, int(rng.choice(cand)))
        predict, best = fit_gp(self.case, history, self.kind, base_history)
        m, s = predict(cand)
        if self.acq == "ei":
            z = (m - best - self.xi) / s
            score = (m - best - self.xi) * norm.cdf(z) + s * norm.pdf(z)
        else:
            score = m + self.kappa * s
        return _pick(self.case, int(cand[_argmax(score, rng)]))


class TPEProposer:
    """Optuna TPE via ask/tell.

    Respecting `allowed`: the study's search space is a CategoricalDistribution over the *allowed* level
    indices of each variable, so a sample can never leave it. Measurements outside the allowed set cannot be
    expressed in that space, so they are left out of the TPE model (they still count as measured). Duplicates of
    measured recipes are drawn again (up to 100 asks, the rejected trials are marked FAIL, which TPE ignores);
    if all draws are duplicates a random unmeasured allowed recipe is used.
    """
    name = "tpe"

    def __init__(self, case: Case, n_startup: int = 5):
        self.case, self.n_startup = case, n_startup

    def propose(self, history: History, allowed: Allowed, rng: np.random.Generator) -> Recipe | None:
        cand = self.case.candidates([r for r, _ in history], allowed)
        if not len(cand):
            return None
        if len(history) < COLD_START:
            return _pick(self.case, int(rng.choice(cand)))
        dists = {f"v{j}": optuna.distributions.CategoricalDistribution(sorted(ok)) for j, ok in enumerate(allowed)}
        sampler = optuna.samplers.TPESampler(seed=int(rng.integers(2**31)), n_startup_trials=self.n_startup)
        study = optuna.create_study(sampler=sampler, direction="maximize")
        for r, v in history:
            if all(level in allowed[j] for j, level in enumerate(r)):
                study.add_trial(optuna.trial.create_trial(
                    params={f"v{j}": level for j, level in enumerate(r)}, distributions=dists, value=v))
        measured = {r for r, _ in history}
        for _ in range(100):
            trial = study.ask(dists)
            recipe = tuple(int(trial.params[f"v{j}"]) for j in range(len(allowed)))
            ok = recipe not in measured and bool(self.case.valid[self.case.index(recipe)])
            if ok:
                return recipe
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
        return _pick(self.case, int(rng.choice(cand)))


def make_algorithms(case: Case, dft: bool = False) -> dict[str, Proposer]:
    """The standard proposer set, keyed by name."""
    kind = "dft" if dft else "onehot"
    suffix = "-dft" if dft else ""
    algos: list[Proposer] = [
        GPProposer(case, "ei", kind=kind, name=f"gp-ei{suffix}"),
        GPProposer(case, "ucb", 1.96, kind=kind, name=f"gp-ucb{suffix}"),
        TPEProposer(case),
        RandomSearch(case),
    ]
    return {a.name: a for a in algos}
