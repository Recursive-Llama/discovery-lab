"""Bounded, deterministic batch reconstruction check against the published 50 runs."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from .algorithms import GPProposer
from .cases import PROJECT_ROOT, load_case
from .episode import RunConfig, run_episode


def validate(seeds: int = 200, output: Path = PROJECT_ROOT/"results/validation.json",
             fantasy_mode: str = "fixed-kernel") -> dict:
    from run import published, table
    start = time.monotonic()
    case = load_case()
    curves = {}
    checks = (10, 15, 20, 30)
    target = np.array([.16, .42, .62, .88])
    distances = {}
    for kind in ("onehot", "dft", "dft-published"):
        rows = []
        for seed in range(seeds):
            algo = GPProposer(case, kind=kind)
            result = run_episode(RunConfig(case, {algo.name: algo}, seed=seed, budget=30,
                                 mode="algorithm-only:gp-ei", batch_size=5, initial_random=5, batch_fantasy=fantasy_mode))
            rows.append(result.best_curve)
            if (seed + 1) % 50 == 0:
                print(f"validate {kind}: {seed+1}/{seeds}", flush=True)
        curves[kind] = np.array(rows)
        shares = (curves[kind][:, np.array(checks)-1] >= 95).mean(0)
        distances[kind] = float(np.abs(shares[1:3] - target[1:3]).sum())
    closest = min(distances, key=distances.get)
    shares = (curves[closest][:, np.array(checks)-1] >= 95).mean(0)
    doc = dict(fantasy_mode=fantasy_mode, seeds=list(range(seeds)), budget=30, batch_size=5, initial_random=5,
               fantasy=("Kriging-believer posterior mean; sklearn conditions on fantasies with observed-data kernel/scaling fixed"
                        if fantasy_mode == "fixed-kernel" else "Kriging-believer posterior mean; sklearn refits including fantasies"),
               selection_rule="minimum sum absolute deviation at n=15 and n=20; descriptive selection on this benchmark",
               closest=closest, distances=distances, target_met=bool(np.all(np.abs(shares[1:3]-target[1:3]) <= .10)),
               elapsed_seconds=time.monotonic()-start, curves={k: v.tolist() for k,v in curves.items()})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(doc, indent=2)+"\n")
    txt = table({**curves, **published()}, checks, ci=True)
    report = (f"# Batch-5 reconstruction validation\n\n{seeds} deterministic seeds per config, budget 30, five shared random initial recipes.\n\n"
              + txt + f"\n\nClosest: **{closest}**. Target at 15/20 met: **{doc['target_met']}**. Runtime {doc['elapsed_seconds']:.2f}s.\n"
              + "\nThis is a sklearn reconstruction, not original EDBO/GpyTorch: kernel priors, fitting and random streams differ. "
                "The notebook-style DFT config uses exclusions, min-max and correlation filtering; the older DFT config uses PCA. "
                "Config selection uses the benchmark outcome; it is not an independent validation or evidence of uplift.\n")
    output.with_suffix(".md").write_text(report)
    print(report)
    return doc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1]/"results/validation.json")
    ap.add_argument("--fantasy", choices=("fixed-kernel", "refit"), default="fixed-kernel")
    a = ap.parse_args()
    if a.seeds < 1:
        ap.error("--seeds must be positive")
    validate(a.seeds, a.output, a.fantasy)
