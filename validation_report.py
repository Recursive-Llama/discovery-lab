"""Render saved reconstruction outcomes with Wilson and paired bootstrap intervals; no fits or oracle reads."""
import json
from pathlib import Path

import numpy as np

from forge_lab.statistics import paired_interval
from run import table, published

ROOT = Path(__file__).resolve().parent


def main() -> None:
    fixed = json.loads((ROOT/"results/validation.json").read_text())
    refit = json.loads((ROOT/"results/validation-refit.json").read_text())
    assert fixed["seeds"] == refit["seeds"] == list(range(200))
    checks = (10,15,20,30)
    curves = {f"{mode}: {kind}": np.array(rows) for mode,doc in (("fixed-kernel",fixed),("refit",refit))
              for kind,rows in doc["curves"].items()}
    initial = next(iter(curves.values()))[:, :5]
    assert all(np.array_equal(rows[:, :5], initial) for rows in curves.values()), "initial designs differ"
    points = np.array(checks)-1
    pub = published()
    target = next(iter(pub.values()))
    target_shares = (target[:,points] >= 95).mean(0)
    distances = {name: float(np.abs((rows[:,points] >= 95).mean(0)[1:3]-target_shares[1:3]).sum())
                 for name,rows in curves.items()}
    closest = min(distances, key=distances.get)
    pairs = [("refit: dft-published", "refit: onehot"),
             ("fixed-kernel: dft-published", "refit: dft-published")]
    paired = {}
    lines = ["# Reconstruction evidence — acceptance not reached\n",
             "200 seeds (0–199) per configuration, budget 30, batch 5, same five random initial recipes. "
             "All shares show 95% Wilson intervals in percentage points. The 50 published/human records are not paired to our seeds.\n",
             table({**curves,**pub},checks,ci=True),
             f"\nClosest across the two bounded checks: **{closest}** (minimum summed absolute discrepancy at 15/20). "
             "No configuration reached the requested ±10 percentage points at both checkpoints.\n",
             "## Controlled paired differences\n\nA minus B; 10,000 paired seed bootstrap resamples, RNG 1729; descriptive 95% percentile intervals, "
             "no multiplicity adjustment. Post-selection results on this benchmark are not independent validation.\n",
             "| A minus B | n | Mean yield delta (95% CI) | Success delta, pp (95% CI) |\n|---|---|---|---|"]
    for a,b in pairs:
        label=f"{a} minus {b}"
        paired[label]={}
        for n in checks:
            x,y=curves[a][:,n-1],curves[b][:,n-1]
            yd=paired_interval(x,y)
            sd=paired_interval(x>=95,y>=95)
            paired[label][str(n)]=dict(yield_points=yd,success_share=sd)
            lines.append(f"| {label} | {n} | {yd['mean']:.2f} [{yd['low']:.2f}, {yd['high']:.2f}] | "
                         f"{100*sd['mean']:.1f} [{100*sd['low']:.1f}, {100*sd['high']:.1f}] |")
    lines += ["\nNo team effect was tested. Task 3 baselines and Tasks 4–6 remain unrun under BRIEF-02's stop-after-failed-acceptance rule. "
              "The original summary remains the Brief 01 report, not a 200-seed ranking.\n",
              f"Measured simulation runtime: refit {refit['elapsed_seconds']:.2f}s; fixed-kernel {fixed['elapsed_seconds']:.2f}s.\n"]
    (ROOT/"results/reconstruction-evidence.md").write_text("\n".join(lines))
    (ROOT/"results/reconstruction-paired.json").write_text(json.dumps(dict(closest=closest,distances=distances,paired=paired),indent=2)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
