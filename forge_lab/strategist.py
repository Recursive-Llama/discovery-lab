"""Strategist: sets the plan between experiments by emitting typed, JSON-serialisable actions."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Callable, ClassVar, Protocol

import numpy as np

from .cases import Allowed, Case, CaseFacts, Recipe


# ---- actions -------------------------------------------------------------------------------------
@dataclass
class ListenTo:
    algorithm: str
    kind: ClassVar[str] = "listen_to"


@dataclass
class Restrict:
    variable: str  # Variable.key
    allowed_levels: list[int]
    kind: ClassVar[str] = "restrict"


@dataclass
class Release:
    variable: str
    kind: ClassVar[str] = "release"


@dataclass
class SetKappa:
    value: float
    kind: ClassVar[str] = "set_kappa"


@dataclass
class Overrule:
    recipe: list[int]
    why: str
    kind: ClassVar[str] = "overrule"


@dataclass
class Hypothesis:
    id: str
    statement: str
    test: str
    variable: str | None = None  # optional machine-checkable target: Variable.key and level index
    level: int | None = None
    kind: ClassVar[str] = "hypothesis"


@dataclass
class HypothesisUpdate:
    id: str
    status: str  # supported | refuted | open
    evidence: str
    kind: ClassVar[str] = "hypothesis_update"


@dataclass
class StandingQuestion:
    text: str
    options: list[str]
    kind: ClassVar[str] = "standing_question"


@dataclass
class Stop:
    kind: ClassVar[str] = "stop"


Action = ListenTo | Restrict | Release | SetKappa | Overrule | Hypothesis | HypothesisUpdate | StandingQuestion | Stop
ACTION_TYPES = {c.kind: c for c in (ListenTo, Restrict, Release, SetKappa, Overrule, Hypothesis, HypothesisUpdate,
                                    StandingQuestion, Stop)}


def action_to_dict(a: Action) -> dict:
    return {"type": a.kind, **asdict(a)}


def action_from_dict(d: dict) -> Action:
    d = dict(d)
    cls = ACTION_TYPES[d.pop("type")]
    return cls(**d)


@dataclass
class StrategistTurn:
    reasoning: str
    actions: list[Action]
    source: str  # "scripted" | "codex" ...


@dataclass
class StrategistState:
    """Everything a strategist may see: facts and measurements so far, never unmeasured yields."""
    case: CaseFacts | Case
    view: str
    budget: int
    history: list[tuple[Recipe, float]]
    allowed: Allowed
    listening: list[str]
    kappa: float
    hypotheses: dict[str, dict]  # id -> {statement, test, status, evidence}
    algorithms: list[str]

    def __post_init__(self) -> None:
        if isinstance(self.case, Case):
            self.case = self.case.facts()

    @property
    def budget_left(self) -> int:
        return self.budget - len(self.history)


class Strategist(Protocol):
    source: str

    def consult(self, state: StrategistState) -> StrategistTurn: ...


# ---- scripted ------------------------------------------------------------------------------------
def level_stats(case: Case | CaseFacts, history: list[tuple[Recipe, float]], var: int) -> dict[int, list[float]]:
    out: dict[int, list[float]] = {}
    for r, y in history:
        out.setdefault(r[var], []).append(y)
    return out


class ScriptedStrategist:
    """SCRIPTED rules, not a model. Reasoning strings are filled from the numbers; every turn is labelled scripted.

    start: listen to every algorithm. After >= 6 results: restrict any variable whose level failed (<10 % yield)
    in >= 3 measurements; state a hypothesis about the variable with the widest spread of level means; at a later
    checkpoint mark it supported/refuted; ask a (uniform-answered) standing question. In the last third of the
    budget lower UCB kappa to 0.5 (exploit).
    """
    source = "scripted"

    def __init__(self, fail_yield: float = 10.0, fail_count: int = 3, min_results: int = 6):
        self.fail_yield, self.fail_count, self.min_results = fail_yield, fail_count, min_results

    def consult(self, s: StrategistState) -> StrategistTurn:
        case, view, n = s.case, s.view, len(s.history)
        actions: list[Action] = []
        notes: list[str] = []
        if n == 0:
            actions += [ListenTo(a) for a in s.algorithms if a not in s.listening]
            notes.append(f"[scripted] No results yet; listening to all {len(s.algorithms)} algorithms: {', '.join(s.algorithms)}.")
            return StrategistTurn(" ".join(notes), actions, self.source)
        ys = np.array([y for _, y in s.history])
        notes.append(f"[scripted] {n} results, best {ys.max():.1f}%, mean {ys.mean():.1f}%, {s.budget_left} experiments left.")
        if n >= self.min_results:
            for j, v in enumerate(case.variables):
                stats = level_stats(case, s.history, j)
                failed = {lvl for lvl, vals in stats.items()
                          if lvl in s.allowed[j] and sum(x < self.fail_yield for x in vals) >= self.fail_count}
                keep = sorted(s.allowed[j] - failed)
                if failed and keep:
                    names = ", ".join(case.level_name(j, lvl, view) for lvl in sorted(failed))
                    notes.append(f"{v.label} level(s) {names} gave <{self.fail_yield:g}% in {self.fail_count}+ runs each; restricting {v.label} to the other {len(keep)}.")
                    actions.append(Restrict(v.key, keep))
            hyp_id = "H1"
            if hyp_id not in s.hypotheses:
                best = None  # (spread, var, best level, best mean, worst level, worst mean)
                for j, v in enumerate(case.variables):
                    means = {lvl: float(np.mean(vals)) for lvl, vals in level_stats(case, s.history, j).items()}
                    if len(means) >= 2:
                        hi, lo = max(means, key=means.get), min(means, key=means.get)
                        if best is None or means[hi] - means[lo] > best[0]:
                            best = (means[hi] - means[lo], j, hi, means[hi], lo, means[lo])
                if best:
                    spread, j, hi, mhi, lo, mlo = best
                    v = case.variables[j]
                    statement = f"{v.label} {case.level_name(j, hi, view)} gives higher yield than average"
                    test = (f"At the next checkpoint, supported if its mean yield (>=3 runs) is at least 5 points above the overall mean, "
                            f"refuted if below the overall mean.")
                    notes.append(f"{v.label} has the widest spread of level means ({case.level_name(j, hi, view)} {mhi:.1f}% vs "
                                 f"{case.level_name(j, lo, view)} {mlo:.1f}%, spread {spread:.1f}); stating {hyp_id}.")
                    actions.append(Hypothesis(hyp_id, statement, test, v.key, hi))
                    actions.append(StandingQuestion(f"Which variable matters most for yield? (after {n} results)",
                                                    [x.label for x in case.variables]))
            else:
                h = s.hypotheses[hyp_id]
                if h["status"] == "open" and h.get("variable") is not None:
                    vals = level_stats(case, s.history, case.var_index(h["variable"])).get(h["level"], [])
                    if len(vals) >= 3:
                        m, overall = float(np.mean(vals)), float(ys.mean())
                        status = "supported" if m >= overall + 5 else "refuted" if m < overall else "open"
                        ev = f"{len(vals)} runs at that level average {m:.1f}% vs overall {overall:.1f}%."
                        notes.append(f"{hyp_id}: {ev} Marking {status}.")
                        actions.append(HypothesisUpdate(hyp_id, status, ev))
                    else:
                        notes.append(f"{hyp_id}: only {len(vals)} runs at that level so far; staying open.")
        if s.budget_left <= s.budget / 3 and s.kappa > 0.5:
            notes.append("Last third of the budget: lowering UCB kappa to 0.5 to exploit.")
            actions.append(SetKappa(0.5))
        return StrategistTurn(" ".join(notes), actions, self.source)


# ---- Codex (interface only) ------------------------------------------------------------------------
class CodexStrategist:
    """Interface + prompt builder + JSON reply parser. Never calls codex by itself: consult() needs an explicit
    `send(prompt) -> reply_text` callable (supplied by a later brief)."""
    source = "codex"

    SCHEMA = ('{"reasoning": "<your reasoning>", "actions": [{"type": "<one of ' + ", ".join(ACTION_TYPES) +
              '>", ...fields of that action...}]}')

    def __init__(self, send: Callable[[str], str] | None = None):
        self.send = send

    def prompt(self, s: StrategistState) -> str:
        case = s.case
        hist = [{"experiment": i + 1, "recipe": case.recipe_dict(r, s.view), "yield": y} for i, (r, y) in enumerate(s.history)]
        allowed = {v.key: [v.levels(s.view)[i] for i in sorted(s.allowed[j])] for j, v in enumerate(case.variables)}
        return "\n".join([
            "You are the strategist of a small experiment-planning team. Algorithms propose experiments; a decision model picks one.",
            "You set the plan. You do not see unmeasured yields.", "", case.brief(s.view, s.budget), "",
            f"Experiments done: {len(s.history)}; left: {s.budget_left}.",
            f"Results so far (JSON): {json.dumps(hist)}",
            f"Allowed levels per variable (key -> names): {json.dumps(allowed)}",
            f"Listening to: {s.listening}; available algorithms: {s.algorithms}; UCB kappa: {s.kappa}",
            f"Open hypotheses: {json.dumps(s.hypotheses, default=str)}", "",
            "Reply with a single JSON object, no other text, of the form:", self.SCHEMA,
            "Variable keys: " + ", ".join(v.key for v in case.variables) + ". Levels in restrict are level indices.",
        ])

    @staticmethod
    def parse(reply: str) -> StrategistTurn:
        text = reply.strip()
        start, end = text.find("{"), text.rfind("}")
        data = json.loads(text[start:end + 1])
        return StrategistTurn(str(data["reasoning"]), [action_from_dict(a) for a in data.get("actions", [])], "codex")

    def consult(self, state: StrategistState) -> StrategistTurn:
        if self.send is None:
            raise NotImplementedError("CodexStrategist is interface-only; pass send= to wire a real transport")
        return self.parse(self.send(self.prompt(state)))
