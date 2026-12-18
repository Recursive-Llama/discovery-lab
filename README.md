# Discovery Lab — agent decision evaluation

An experimental environment for evaluating decisions under a fixed experiment budget. Built in October 2026 to investigate how agents select experiments, learn from feedback, compare alternative policies and make decisions that can be replayed and graded.

The original evaluation domain is the published EDBO optimisation benchmark. An offline oracle reveals outcomes after a decision is committed, so the evaluator can measure decision regret without exposing the answer to the decision-maker.

## Architecture

- **Case and oracle** — named or anonymised views over a fixed benchmark.
- **Proposers** — random search, Gaussian-process acquisition and TPE baselines.
- **Decision and strategist** — separate selection and higher-level strategy; scripted controls and injectable provider transport.
- **Episode** — budgeted execution, sealed choices and feedback.
- **Recording and branching** — structured events, deterministic seeded replay and counterfactual branches.
- **Validation** — controls for oracle leakage, batch commitment, replay and consistent grading.

This is an experimental evaluation harness, not a demonstration that language models outperform Bayesian optimisation. Scripted controls are not measurements of LLM capability.

## Reproduce the offline tests

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/). Retrieve the separate, MIT-licensed EDBO upstream repository; its data is not redistributed here.

```sh
git clone https://github.com/b-shields/edbo.git ../edbo
git -C ../edbo checkout 9b41eac3f6d9e520547702fd5b0c7ef6441625a4
FORGE_LAB_DATA_ROOT="$(cd ../edbo/experiments/data && pwd)" uv run pytest -q
```

**Verified on 18 December 2026:** 29 tests passed in 7.41 seconds on Apple Silicon using the extracted source, the upstream dataset at the pinned revision, and the original harness's installed Python environment. No live model credentials were supplied. Provider transport tests use mocks. A fresh dependency installation was not independently tested.

The same data path can be used to run the historical baseline/replay entry point (`uv run python run.py`).

## Provenance and scope

The source is an extracted snapshot of the October 2026 research project, not a newly invented project. Internal handoffs, raw datasets, recorded runs and original result files are excluded. The new documentation and verification were added in December 2026.

See [provenance](PROVENANCE.md). The source is made available for inspection; no new software license is asserted here. EDBO retains its upstream license and attribution.
