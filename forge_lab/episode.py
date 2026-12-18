"""One episode: a team (strategist + algorithms + decision model) spends a budget of experiments on a case."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .algorithms import Proposer
from .cases import Allowed, Case, Recipe
from .decision import DecisionModel, Question
from .record import Recorder
from .strategist import (Action, Hypothesis, HypothesisUpdate, ListenTo, Overrule, Release, Restrict, SetKappa,
                         StandingQuestion, Stop, Strategist, StrategistState, action_to_dict)

INSTRUCTIONS = ("Choose which experiment to run next. The goal is the highest-yield recipe within the remaining "
                "budget. Give a probability to every option reflecting how likely it is to be the best next experiment.")


def default_checkpoint(results: int) -> bool:
    """Strategist is consulted at the start and then every 4 results."""
    return results % 4 == 0


@dataclass
class ForceChoice:
    """Branch substitution: at `round`, run this recipe (one of that round's options) instead of the model's pick."""
    round: int
    recipe: Recipe


@dataclass
class InsertAction:
    """Branch substitution: at `round`, apply this action after the strategist's own turn (or in place of it)."""
    round: int
    action: Action


Substitution = ForceChoice | InsertAction


@dataclass
class RunConfig:
    case: Case
    algorithms: dict[str, Proposer]
    seed: int = 0
    view: str = "named"
    budget: int = 15
    mode: str = "team"  # team | random | algorithm-only:<name>
    decision: DecisionModel | None = None
    strategist: Strategist | None = None
    checkpoint: Callable[[int], bool] = default_checkpoint
    fork: tuple[int, int] | None = None  # (round k, branch seed): randomness after round k is re-drawn (round k itself replays exactly)
    substitution: Substitution | None = None
    label: str = ""
    hide_proposer: bool = False
    batch_size: int = 1
    initial_random: int | None = None
    batch_fantasy: str = "fixed-kernel"

    @property
    def run_id(self) -> str:
        tail = f"-fork{self.fork[0]}.{self.fork[1]}" if self.fork else ""
        return f"{self.case.id}-{(self.label or self.mode).replace(':', '_')}-{self.view}-s{self.seed}{tail}"


@dataclass
class Result:
    events: list[dict]
    history: list[tuple[Recipe, float]]
    best_curve: list[float]  # best-so-far after each experiment
    final: dict
    recorder: Recorder = field(repr=False, default=None)


def run_episode(cfg: RunConfig) -> Result:
    if cfg.batch_size < 1 or cfg.budget < 1:
        raise ValueError("budget and batch_size must be positive")
    if cfg.batch_size > 1:
        from .batch import run_batches
        return run_batches(cfg)
    case, view, B = cfg.case, cfg.view, cfg.budget
    rec = Recorder(cfg.run_id, case.id, cfg.seed, view, B)
    names = list(cfg.algorithms)

    def rng(rnd: int, stream: int) -> np.random.Generator:
        tail = [cfg.fork[1] + 1] if cfg.fork and rnd > cfg.fork[0] else []
        return np.random.default_rng([cfg.seed, rnd, stream, *tail])

    history: list[tuple[Recipe, float]] = []
    best_curve: list[float] = []
    allowed: Allowed = case.full_allowed()
    listening: list[str] = []
    kappa = 1.96
    hypotheses: dict[str, dict] = {}
    standing: StandingQuestion | None = None
    pending_overrule: tuple[Recipe, str] | None = None
    stop = False
    cost = 0.0
    team = cfg.mode == "team"
    if team:  # algorithm objects are shared across runs: start every team run from the default kappa
        for algo in cfg.algorithms.values():
            if hasattr(algo, "kappa"):
                algo.kappa = kappa
    only = cfg.mode.split(":", 1)[1] if cfg.mode.startswith("algorithm-only:") else ("random" if cfg.mode == "random" else None)
    if team and (cfg.decision is None):
        raise ValueError("team mode needs a decision model")
    if not team and only not in cfg.algorithms:
        raise ValueError(f"unknown mode {cfg.mode!r}")

    def emit(type: str, rnd: int, **kw) -> None:
        rec.emit(type, rnd, used=len(history), **kw)

    def apply(a: Action, rnd: int) -> str:
        """Apply one action; return a short outcome note for the record."""
        nonlocal allowed, kappa, standing, pending_overrule, stop
        if isinstance(a, ListenTo):
            if a.algorithm not in cfg.algorithms:
                return "ignored: unknown algorithm"
            if a.algorithm not in listening:
                listening.append(a.algorithm)
            return "ok"
        if isinstance(a, (Restrict, Release)):
            j = case.var_index(a.variable)
            levels = frozenset(a.allowed_levels) & frozenset(range(case.shape[j])) if isinstance(a, Restrict) else frozenset(range(case.shape[j]))
            if not levels:
                return "ignored: empty level set"
            allowed = tuple(levels if k == j else s for k, s in enumerate(allowed))
            return "ok"
        if isinstance(a, SetKappa):
            kappa = a.value
            for algo in cfg.algorithms.values():
                if hasattr(algo, "kappa"):
                    algo.kappa = kappa
            return "ok"
        if isinstance(a, Overrule):
            r = tuple(a.recipe)
            if len(r) != len(case.shape) or not case.valid[case.index(r)] or r in {h[0] for h in history}:
                return "ignored: not an unmeasured recipe in the table"
            pending_overrule = (r, a.why)
            return "ok"
        if isinstance(a, Hypothesis):
            hypotheses[a.id] = {"statement": a.statement, "test": a.test, "status": "open", "evidence": "",
                                "variable": a.variable, "level": a.level}
            emit("hypothesis", rnd, lifecycle="stated", id=a.id, statement=a.statement, test=a.test, status="open")
            return "ok"
        if isinstance(a, HypothesisUpdate):
            if a.id not in hypotheses:
                return "ignored: unknown hypothesis"
            hypotheses[a.id].update(status=a.status, evidence=a.evidence)
            emit("hypothesis", rnd, lifecycle="updated", id=a.id, statement=hypotheses[a.id]["statement"],
                 status=a.status, evidence=a.evidence)
            return "ok"
        if isinstance(a, StandingQuestion):
            standing = a
            return "ok"
        if isinstance(a, Stop):
            stop = True
            return "ok"
        return "ignored: unknown action"

    def best() -> float:
        return max((y for _, y in history), default=float("nan"))

    for rnd in range(1, B + 1):
        n = len(history)
        # ---- strategist ------------------------------------------------------------------------
        if team:
            if cfg.strategist and cfg.checkpoint(n):
                st = StrategistState(case, view, B, list(history), allowed, list(listening), kappa, hypotheses, names)
                turn = cfg.strategist.consult(st)
                outcomes = [apply(a, rnd) for a in turn.actions]
                emit("strategist", rnd, source=turn.source, stated_reasoning=turn.reasoning,
                     actions=[action_to_dict(a) for a in turn.actions], outcomes=outcomes)
            if not cfg.strategist and not listening:
                listening.extend(names)
            if isinstance(cfg.substitution, InsertAction) and cfg.substitution.round == rnd:
                out = apply(cfg.substitution.action, rnd)
                emit("intervention", rnd, action=action_to_dict(cfg.substitution.action), outcome=out)
            if stop:
                break
        # ---- proposals -------------------------------------------------------------------------
        if not case.candidates([r for r, _ in history], allowed).size:
            allowed = case.full_allowed()
            emit("allowed_reset", rnd, note="no unmeasured recipe satisfied the restrictions; restrictions released")
            if not case.candidates([r for r, _ in history], allowed).size:
                break
        proposers = [only] if not team else list(listening)
        options: dict[Recipe, list[str]] = {}
        for pname in proposers:
            idx = names.index(pname)
            r = cfg.algorithms[pname].propose(history, allowed, rng(rnd, 10 + idx))
            if r is not None:
                options.setdefault(r, []).append(pname)
        if team and pending_overrule:
            options.setdefault(pending_overrule[0], []).append("strategist-overrule")
            pending_overrule = None
        if not options:  # nothing proposed (e.g. no listened-to algorithm): fall back to a random allowed recipe
            cand = case.candidates([r for r, _ in history], allowed)
            r = tuple(int(i) for i in case.grid[int(rng(rnd, 3).choice(cand))])
            options[r] = ["fallback-random"]
        order = list(options)
        if len(order) > 1:
            order = [order[i] for i in rng(rnd, 1).permutation(len(order))]
        keys = {f"opt{i + 1}": r for i, r in enumerate(order)}
        text = {k: case.describe(r, view) +
                ("" if cfg.hide_proposer else f" [proposed_by: {', '.join(options[r])}]")
                for k, r in keys.items()}
        # ---- decision --------------------------------------------------------------------------
        who, forced = f"algorithm-only:{only}" if not team else cfg.decision.source, None
        probs: dict[str, float] | None = None
        conf = None
        if len(keys) == 1:
            choice = next(iter(keys))
            who = who if not team else "only_option"
        else:
            state = {"task": case.brief(view, B), "budget_left": B - n,
                     "results": [{"recipe": case.recipe_dict(r, view), "yield": y} for r, y in history]}
            q = Question("next_experiment", INSTRUCTIONS, text, state,
                         {"recipes": {k: list(r) for k, r in keys.items()}, "history": [[list(r), y] for r, y in history],
                          "budget_left": B - n, "budget": B, "seed": int(rng(rnd, 2).integers(2**31))})
            qs = [q]
            if standing:
                sopts = {f"s{i + 1}": o for i, o in enumerate(standing.options)}
                qs.append(Question("standing", standing.text, sopts, state, {"seed": int(rng(rnd, 4).integers(2**31))}))
            ans = (cfg.decision.ask_many(qs) if hasattr(cfg.decision, "ask_many") and len(qs) > 1
                   else {x.name: cfg.decision.ask(x) for x in qs})
            a = ans["next_experiment"]
            choice, probs, conf = a.choice, a.probabilities, a.confidence
            cost += sum(x.cost_usd for x in ans.values())
            if "standing" in ans:
                s = ans["standing"]
                emit("standing_answer", rnd, text=standing.text, options=sopts, choice=s.choice,
                     probabilities=s.probabilities, confidence=s.confidence, source=s.source)
        if team and len(keys) == 1 and standing:  # standing question still gets asked on forced rounds
            sopts = {f"s{i + 1}": o for i, o in enumerate(standing.options)}
            s = cfg.decision.ask(Question("standing", standing.text, sopts, {}, {"seed": int(rng(rnd, 4).integers(2**31))}))
            cost += s.cost_usd
            emit("standing_answer", rnd, text=standing.text, options=sopts, choice=s.choice,
                 probabilities=s.probabilities, confidence=s.confidence, source=s.source)
        model_choice = choice
        if isinstance(cfg.substitution, ForceChoice) and cfg.substitution.round == rnd:
            match = [k for k, r in keys.items() if r == tuple(cfg.substitution.recipe)]
            if not match:
                raise ValueError("forced recipe is not among this round's options")
            choice, forced = match[0], True
        # ---- measure and record ----------------------------------------------------------------
        true = {k: case.yield_of(r) for k, r in keys.items()}
        chosen = keys[choice]
        before = best()
        best_opt = max(true.values())
        emit("decision", rnd, who_decided=who, history=[[list(r), y] for r, y in history],
             options=[{"key": k, "recipe": list(r), "text": text[k], "proposed_by": options[r], "true_yield": true[k]}
                      for k, r in keys.items()],
             choice=choice, model_choice=model_choice, forced=bool(forced), probabilities=probs, confidence=conf,
             best_option_yield=best_opt, chosen_yield=true[choice], regret=best_opt - true[choice],
             best_so_far_before=None if not history else before)
        history.append((chosen, true[choice]))
        best_curve.append(best())
        rec.events[-1]["best_so_far_after"] = best_curve[-1]
    used = len(history)
    final = {"best_found": best(), "best_recipe": list(max(history, key=lambda h: h[1])[0]) if history else None,
             "case_best": case.best_yield, "gap_to_case_best": case.best_yield - best() if history else None,
             "experiments_used": used, "model_cost_usd": cost, "stopped_early": used < B}
    emit("final", B, **final)
    return Result(rec.events, history, best_curve, final, rec)
