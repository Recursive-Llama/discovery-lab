"""Batched algorithm controls: Kriging believer with no feedback until the batch is fixed."""
from __future__ import annotations

import numpy as np

from .algorithms import GPProposer, History, Proposer, RandomSearch, fit_gp
from .cases import Allowed, Case, Recipe
from .episode import Result, RunConfig
from .record import Recorder


def propose_batch(case: Case, algo: Proposer, history: History, allowed: Allowed,
                  rng: np.random.Generator, size: int, initial_random: int = 5,
                  fantasy_mode: str = "fixed-kernel") -> tuple[list[Recipe], list[float]]:
    """Return committed recipes and fantasies; never access the oracle.

    GP fantasies are posterior means in yield units. In fixed-kernel mode, kernel
    and scaling are fitted only to real observations. Refit mode re-estimates
    them including fantasies. Other established proposers use
    constant-liar (observed mean); initial random points use zero placeholders solely
    to exclude duplicates. Every GP fit uses sklearn, including fantasy fits.
    """
    if fantasy_mode not in ("fixed-kernel", "refit"):
        raise ValueError("unknown fantasy mode")
    fantasy = list(history)
    selected, lies = [], []
    for _ in range(size):
        proposer = RandomSearch(case) if len(fantasy) < initial_random else algo
        base = history if (fantasy_mode == "fixed-kernel" and len(history) >= initial_random
                           and isinstance(proposer, GPProposer)) else None
        recipe = (proposer.propose(fantasy, allowed, rng, base_history=base)
                  if isinstance(proposer, GPProposer) else proposer.propose(fantasy, allowed, rng))
        if recipe is None:
            break
        lie = float(np.mean([y for _, y in history])) if history else 0.0
        if isinstance(algo, GPProposer) and len(fantasy) >= initial_random:
            predict, _ = fit_gp(case, fantasy, algo.kind, base_history=base)
            mean, _ = predict(np.array([case.index(recipe)]))
            y = np.array([v for _, v in (history if base is not None else fantasy)])
            lie = float(mean[0] * max(y.std(), 1e-6) + y.mean())
        fantasy.append((recipe, lie))
        selected.append(recipe)
        lies.append(lie)
    return selected, lies


def run_batches(cfg: RunConfig) -> Result:
    """Batches are algorithm-only controls; team decisions retain sequential semantics."""
    if cfg.mode == "team" or cfg.fork or cfg.substitution:
        raise ValueError("batch_size > 1 supports algorithm-only/random controls, without branch substitutions")
    case = cfg.case
    name = "random" if cfg.mode == "random" else cfg.mode.removeprefix("algorithm-only:")
    if name not in cfg.algorithms:
        raise ValueError(f"unknown mode {cfg.mode!r}")
    algo = cfg.algorithms[name]
    rec = Recorder(cfg.run_id, case.id, cfg.seed, cfg.view, cfg.budget)
    history, curve = [], []
    initial = cfg.initial_random if cfg.initial_random is not None else 5
    if initial < cfg.batch_size:
        raise ValueError("initial_random must cover the first batch")
    while len(history) < cfg.budget:
        start = len(history)
        rng = np.random.default_rng([cfg.seed, start + 1, 10])
        selected, lies = propose_batch(case, algo, history, case.full_allowed(), rng,
                                      min(cfg.batch_size, cfg.budget - start), initial, cfg.batch_fantasy)
        if not selected:
            break
        # This event is emitted before *any* true yield in this batch is read.
        rec.emit("batch_selected", start + 1, used=start, batch_size=len(selected),
                 recipes=[list(r) for r in selected], fantasies=lies, fantasy_mode=cfg.batch_fantasy,
                 history=[[list(r), y] for r, y in history], source=name)
        prior = [[list(r), y] for r, y in history]
        for offset, recipe in enumerate(selected):
            y = case.yield_of(recipe)
            before = max((v for _, v in history), default=None)
            text = case.describe(recipe, cfg.view)
            if not cfg.hide_proposer:
                text += f" [proposed_by: {name}]"
            rec.emit("decision", start + offset + 1, used=len(history),
                     batch_start=start + 1, history=prior, who_decided=f"algorithm-only:{name}",
                     options=[dict(key="opt1", recipe=list(recipe), text=text, proposed_by=[name], true_yield=y)],
                     choice="opt1", model_choice="opt1", forced=False, probabilities=None, confidence=None,
                     chosen_yield=y, best_option_yield=y, regret=0.0, best_so_far_before=before,
                     best_so_far_after=max(y, before) if before is not None else y)
            history.append((recipe, y))
            curve.append(max(v for _, v in history))
    best = max((y for _, y in history), default=None)
    final = dict(best_found=best, best_recipe=list(max(history, key=lambda h: h[1])[0]) if history else None,
                 case_best=case.best_yield, gap_to_case_best=case.best_yield-best if best is not None else None,
                 experiments_used=len(history), model_cost_usd=0.0, stopped_early=len(history) < cfg.budget)
    rec.emit("final", cfg.budget, used=len(history), **final)
    return Result(rec.events, history, curve, final, rec)
