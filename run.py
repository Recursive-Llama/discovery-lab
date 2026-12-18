"""CLI: (1) baselines vs published GP-EI and humans, (2) scripted team runs, (3) one branch demo -> results/summary.md."""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

from forge_lab.algorithms import GPProposer, RandomSearch, TPEProposer, make_algorithms
from forge_lab.branch import branch, scout_action, second_choice
from forge_lab.cases import DATA_ROOT, Case, load_case
from forge_lab.decision import ScriptedDecision
from forge_lab.episode import InsertAction, RunConfig, run_episode
from forge_lab.strategist import ScriptedStrategist

EDBO = DATA_ROOT.parent  # .../experiments
CHECKS = (5, 10, 15, 20, 25, 30)
OUT = Path(__file__).parent / "results"


def published() -> dict[str, np.ndarray]:
    """Best-so-far curves (runs x 100) of the published GP-EI (batch 5, DFT) runs and the 50 human players."""
    with open(EDBO / "arylation_bo_results_GP-EI_bs=5.csv", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))[1:]
    gp = np.array([[float(x) for x in r[1:]] for r in rows])
    with open(EDBO / "arylation_game_summary.csv", newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        humans = np.array([[float(r[f"yield_{i}"] or "nan") for i in range(1, 101)] for r in rd])
    return {"Published GP-EI (batch 5, DFT)": np.maximum.accumulate(gp, axis=1),
            "Humans (50 players, best carried forward)": np.fmax.accumulate(humans, axis=1)}  # players stopped at 10-100 rounds; best-so-far carries forward


def baseline_curves(case: Case, seeds: int, budget: int = 30) -> dict[str, np.ndarray]:
    methods = {
        "Random": RandomSearch(case),
        "GP-EI (one-hot, batch 1)": GPProposer(case, "ei", name="gp-ei"),
        "GP-UCB k=1.96": GPProposer(case, "ucb", 1.96, name="gp-ucb-1.96"),
        "GP-UCB k=0.5": GPProposer(case, "ucb", 0.5, name="gp-ucb-0.5"),
        "Optuna TPE": TPEProposer(case),
        "GP-EI (DFT descriptors, batch 1)": GPProposer(case, "ei", kind="dft", name="gp-ei-dft"),
    }
    out = {}
    for label, algo in methods.items():
        curves = [run_episode(RunConfig(case, {algo.name: algo}, seed=s, budget=budget, mode=f"algorithm-only:{algo.name}")).best_curve
                  for s in range(seeds)]
        out[label] = np.array(curves)
    return out


def table(curves: dict[str, np.ndarray], checks=CHECKS, ci: bool = False) -> str:
    head = "| Method | " + " | ".join(f"n={n}" for n in checks) + " |\n|---|" + "---|" * len(checks)
    def share_cell(c, n):
        count, total = int((c[:, n-1] >= 95).sum()), len(c)
        point = f"{100 * count / total:.1f}%" if ci else f"{100 * count / total:.0f}%"
        if ci:
            from forge_lab.statistics import wilson
            low, high = wilson(count, total)
            return f"{point} [{100*low:.1f}, {100*high:.1f}]"
        return point

    share = [head.replace("Method", "Share reaching >=95% yield")]
    med = [head.replace("Method", "Median best yield")]
    for label, c in curves.items():
        share.append(f"| {label} | " + " | ".join(share_cell(c, n) for n in checks) + " |")
        med.append(f"| {label} | " + " | ".join(f"{np.median(c[:, n - 1]):.1f}" for n in checks) + " |")
    return "\n".join(share) + "\n\n" + "\n".join(med)


def team_config(case: Case, seed: int, view: str, budget: int = 15, hide_proposer: bool = False) -> RunConfig:
    return RunConfig(case, make_algorithms(case), seed=seed, view=view, budget=budget, mode="team",
                     decision=ScriptedDecision(case), strategist=ScriptedStrategist(), label="team-scripted", hide_proposer=hide_proposer)


def team_runs(case: Case, seeds: int, budget: int = 15, write: int = 5, hide_proposer: bool = False) -> tuple[str, dict]:
    stats, curves = {}, {}
    for view in ("named", "anonymised"):
        finals, regrets, cur = [], [], []
        for s in range(seeds):
            r = run_episode(team_config(case, s, view, budget, hide_proposer))
            cur.append(r.best_curve)
            finals.append(r.final["best_found"])
            regrets += [e["regret"] for e in r.events if e["type"] == "decision" and e["who_decided"] != "only_option"]
            if s < write:
                r.recorder.write(OUT / "runs" / f"{r.recorder.stamp['run_id']}.jsonl")
        curves[f"Scripted team ({view})"] = np.array(cur)
        stats[view] = (np.array(finals), np.mean(regrets))
    same = bool(np.array_equal(curves["Scripted team (named)"], curves["Scripted team (anonymised)"]))
    txt = table(curves, (5, 10, 15))
    txt += "\n\n| View | median final best | share >=95% | mean decision regret (pts) |\n|---|---|---|---|\n"
    for view, (f, rg) in stats.items():
        txt += f"| {view} | {np.median(f):.1f} | {100 * (f >= 95).mean():.0f}% | {rg:.1f} |\n"
    txt += (f"\nNamed and anonymised curves identical across all seeds: **{same}** (expected: the scripted stand-ins read "
            f"level indices, not names, so the view only changes recorded text).\n")
    return txt, curves


def branch_demo(case: Case, n_seeds: int) -> str:
    base = team_config(case, 0, "named")
    recorded = run_episode(base).events
    hist5 = run_episode(base).history[:5]
    lines = ["| Substitution | round | recorded final | original median / mean | branch median / mean | share>=95 orig -> branch | branch better / worse |",
             "|---|---|---|---|---|---|---|"]
    subs = {"choose second-ranked option": (5, second_choice(recorded, 5)),
            "scout: restrict Ligand to least-explored half": (5, InsertAction(5, scout_action(case, hist5, "ligand")))}
    for label, (k, sub) in subs.items():
        s = branch(recorded, base, k, sub, n_seeds).summary()
        lines.append(f"| {label} | {k} | {s['recorded_final_best']:.1f} | {s['original_median']:.1f} / {s['original_mean']:.1f} | "
                     f"{s['branch_median']:.1f} / {s['branch_mean']:.1f} | {100 * s['share_ge_95_original']:.0f}% -> "
                     f"{100 * s['share_ge_95_branch']:.0f}% | {100 * s['branch_better']:.0f}% / {100 * s['branch_worse']:.0f}% |")
    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "validate":
        from forge_lab.validation import main as validate_main
        sys.argv.pop(1)
        validate_main()
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--branch-seeds", type=int, default=20)
    ap.add_argument("--hide-proposer", action="store_true", help="Ablation: hide algorithm names in option text")
    a = ap.parse_args()
    t0 = time.time()
    case = load_case()
    parts = ["# Discovery Lab harness: direct arylation results\n",
             f"Case best yield {case.best_yield:.2f}% over {int(case.valid.sum())} recipes; {a.seeds} seeds per method.\n"]
    base = baseline_curves(case, a.seeds)
    t1 = time.time()
    allc = {**base, **published()}
    parts += ["## 1. Baselines (best-so-far after n experiments)\n", table(allc),
              f"\nOur runs: batch 1, one-hot (or DFT where stated), {a.seeds} seeds. Published rows: 50 runs/players, "
              "first n experiments of the run order (GP-EI is batch 5, so n=5 is one batch).\n"]
    txt, _ = team_runs(case, a.seeds, hide_proposer=a.hide_proposer)
    t2 = time.time()
    parts += ["## 2. Scripted team (scripted strategist + scripted decision), budget 15\n", txt]
    parts += ["## 3. Branch demo (scripted team, named view, seed 0)\n", branch_demo(case, a.branch_seeds)]
    t3 = time.time()
    parts.append(f"\nRuntime: baselines {t1 - t0:.0f}s, team runs {t2 - t1:.0f}s, branch demo {t3 - t2:.0f}s, total {t3 - t0:.0f}s.\n")
    OUT.mkdir(exist_ok=True)
    (OUT / "summary.md").write_text("\n".join(parts), encoding="utf-8")
    print("\n".join(parts))


if __name__ == "__main__":
    main()
