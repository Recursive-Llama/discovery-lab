import json
from dataclasses import replace

import pytest

from forge_lab.algorithms import make_algorithms
from forge_lab.cases import load_case
from forge_lab.decision import Answer, jev_request
from forge_lab.episode import RunConfig, run_episode


@pytest.fixture(scope="module")
def case():
    return load_case()


@pytest.mark.parametrize("hide", [False, True])
def test_proposer_text_and_sealed_oracle(case, monkeypatch, hide):
    pending = False
    original = case.yield_of
    calls = []

    def oracle(recipe):
        assert not pending, "oracle accessed before model chose"
        calls.append(recipe)
        return original(recipe)

    class Spy:
        source = "fake"

        def ask(self, q):
            nonlocal pending
            pending = True
            # There have been oracle calls only for previously recorded decisions.
            assert len(calls) == prior_option_count[0]
            body = json.dumps(jev_request([q]))
            assert "true_yield" not in body and "best_option_yield" not in body
            assert "true_yield" not in json.dumps(q.context)
            assert all(("proposed_by:" in text) != hide for text in q.options.values())
            prior_option_count[0] += len(q.options)
            choice = next(iter(q.options))
            pending = False
            return Answer(choice, {k: float(k == choice) for k in q.options}, 1.0, self.source)

    prior_option_count = [0]
    monkeypatch.setattr(case, "yield_of", oracle)
    cfg = RunConfig(case, make_algorithms(case), budget=6, decision=Spy(), hide_proposer=hide)
    result = run_episode(cfg)
    for event in result.events:
        if event["type"] == "decision":
            assert all(o["true_yield"] == original(tuple(o["recipe"])) for o in event["options"])


@pytest.mark.parametrize("fantasy_mode", ["fixed-kernel", "refit"])
def test_batch_is_committed_before_grading(case, monkeypatch, fantasy_mode):
    from forge_lab.algorithms import GPProposer
    from forge_lab.record import Recorder
    original = case.yield_of
    committed = []
    emit = Recorder.emit

    def spy_emit(self, kind, rnd, **fields):
        if kind == "batch_selected":
            assert not committed
            committed.extend(tuple(r) for r in fields["recipes"])
        return emit(self, kind, rnd, **fields)

    def spy_oracle(recipe):
        assert recipe == committed.pop(0)
        return original(recipe)

    monkeypatch.setattr(Recorder, "emit", spy_emit)
    monkeypatch.setattr(case, "yield_of", spy_oracle)
    a = GPProposer(case)
    cfg = RunConfig(case, {a.name: a}, budget=12, mode="algorithm-only:gp-ei", batch_size=5, batch_fantasy=fantasy_mode)
    r = run_episode(cfg)
    assert len(r.history) == 12 == len(set(x for x, _ in r.history))
    batches = [e for e in r.events if e["type"] == "batch_selected"]
    assert [len(e["recipes"]) for e in batches] == [5, 5, 2]
    assert [len(e["history"]) for e in batches] == [0, 5, 10]
    assert r.history == run_episode(cfg).history


def test_published_features_are_finite_scaled_and_not_pca(case):
    import numpy as np
    x = case.matrix("dft-published")
    assert x.shape[0] == 1728 and x.shape[1] > 5
    assert np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1
    assert x.shape != case.matrix("dft").shape


def test_strategist_receives_metadata_without_sealed_table(case):
    from forge_lab.strategist import StrategistState, CodexStrategist
    state = StrategistState(case, "named", 15, [], case.full_allowed(), [], 1.96, {}, ["gp-ei"])
    assert not any(hasattr(state.case, k) for k in ("yields", "flat", "best_yield", "best_recipe", "yield_of", "gp_cache"))
    prompt = CodexStrategist().prompt(state)
    assert "Results so far (JSON): []" in prompt and "true_yield" not in prompt


def test_believer_keeps_real_data_kernel_and_scaler(case):
    import numpy as np
    from forge_lab.algorithms import fit_gp
    history = [(r, case.yield_of(r)) for r in case.recipes()[::170][:5]]
    recipe = case.recipes()[55]
    predict, best = fit_gp(case, history, "dft-published")
    mean, _ = predict(np.array([case.index(recipe)]))
    values = np.array([y for _, y in history])
    lie = float(mean[0] * values.std() + values.mean())
    conditioned, incumbent = fit_gp(case, history+[(recipe,lie)], "dft-published", base_history=history)
    assert np.array_equal(predict.kernel.theta, conditioned.kernel.theta)
    assert incumbent == best
    assert np.isfinite(conditioned(np.array([case.index(recipe)]))[0]).all()


def test_wilson_endpoints_and_paired_identity():
    from forge_lab.statistics import wilson, paired_interval
    assert wilson(0, 200)[1] == pytest.approx(.0188453264)
    assert wilson(200, 200)[0] == pytest.approx(.9811546736)
    assert paired_interval([1,2,3], [1,2,3])["low"] == 0
    with pytest.raises(ValueError):
        wilson(2,1)
