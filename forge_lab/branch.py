"""Branched replays: re-run a recorded run to round k, substitute one action, redraw the remaining randomness."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .cases import Case
from .episode import ForceChoice, InsertAction, RunConfig, Substitution, run_episode
from .strategist import Restrict


@dataclass
class BranchResult:
    round: int
    substitution: Substitution
    recorded_final: float
    original: list[float]  # final best per branch seed, no substitution
    branch: list[float]  # final best per branch seed, with substitution

    def summary(self) -> dict:
        o, b = np.array(self.original), np.array(self.branch)
        return {"round": self.round, "n_seeds": len(o), "recorded_final_best": self.recorded_final,
                "original_median": float(np.median(o)), "branch_median": float(np.median(b)),
                "original_mean": float(o.mean()), "branch_mean": float(b.mean()),
                "share_ge_95_original": float((o >= 95).mean()), "share_ge_95_branch": float((b >= 95).mean()),
                "branch_better": float((b > o).mean()), "branch_worse": float((b < o).mean())}


def scout_action(case: Case, history: list, variable: str) -> Restrict:
    """Restrict `variable` to the least-measured half of its levels (ties: lower index first)."""
    j = case.var_index(variable)
    counts = {lvl: 0 for lvl in range(case.shape[j])}
    for r, _ in history:
        counts[r[j]] += 1
    order = sorted(counts, key=lambda lvl: (counts[lvl], lvl))
    return Restrict(variable, sorted(order[: max(1, len(order) // 2)]))


def second_choice(events: list[dict], k: int) -> ForceChoice:
    """Substitution: at round k take the option the model rated second highest (by its own probabilities)."""
    d = next(e for e in events if e["type"] == "decision" and e["round"] == k)
    if len(d["options"]) < 2 or not d["probabilities"]:
        raise ValueError(f"round {k} had no alternative option to force")
    ranked = sorted(d["options"], key=lambda o: -d["probabilities"][o["key"]])
    alt = next(o for o in ranked if o["key"] != d["choice"])
    return ForceChoice(k, tuple(alt["recipe"]))


def branch(recorded: list[dict], base: RunConfig, k: int, substitution: Substitution, n_seeds: int = 20) -> BranchResult:
    """`base` must be the config that produced `recorded` (without fork/substitution). The replay prefix is
    checked against the recorded decisions before branching, so a mismatch fails loudly."""
    probe = run_episode(replace(base, fork=None, substitution=None))
    rec_dec = [e for e in recorded if e["type"] == "decision"]
    new_dec = [e for e in probe.events if e["type"] == "decision"]
    if [(e["round"], e["choice"], e["chosen_yield"]) for e in rec_dec[:k]] != [(e["round"], e["choice"], e["chosen_yield"]) for e in new_dec[:k]]:
        raise ValueError("replay does not reproduce the recorded prefix")
    recorded_final = next(e for e in recorded if e["type"] == "final")["best_found"]
    orig, br = [], []
    for s in range(n_seeds):
        orig.append(run_episode(replace(base, fork=(k, s), substitution=None)).final["best_found"])
        br.append(run_episode(replace(base, fork=(k, s), substitution=substitution)).final["best_found"])
    return BranchResult(k, substitution, recorded_final, orig, br)
