import json
import math
from dataclasses import replace

import numpy as np
import pytest

from forge_lab.algorithms import GPProposer, RandomSearch, TPEProposer, make_algorithms
from forge_lab.branch import branch, scout_action, second_choice
from forge_lab.cases import load_case
from forge_lab.decision import JEV_ENDPOINT, JEV_MODEL, JEVDecision, Question, ScriptedDecision, jev_request, jev_response
from forge_lab.episode import InsertAction, RunConfig, run_episode
from forge_lab.strategist import (CodexStrategist, Restrict, ScriptedStrategist, StrategistState, action_from_dict,
                                  action_to_dict, Overrule, Hypothesis)


@pytest.fixture(scope="module")
def case():
    return load_case()


def team(case, seed=0, view="named", budget=15, **kw):
    kw = {"decision": ScriptedDecision(case), "strategist": ScriptedStrategist(), **kw}
    return RunConfig(case, make_algorithms(case), seed=seed, view=view, budget=budget, **kw)


def test_oracle_covers_all_unique_recipes(case):
    recipes = case.recipes()
    assert len(recipes) == 1728 == len(set(recipes))
    assert all(0 <= case.yield_of(r) <= 100 for r in recipes)
    assert case.best_yield == 100.0 and case.yield_of(case.best_recipe) == 100.0


def test_views_and_brief(case):
    r = case.best_recipe
    assert "CgMe-PPh" in case.describe(r, "named") and "105 °C" in case.describe(r, "named")
    anon = case.describe(r, "anonymised")
    assert "Ligand K" in anon and "Temperature mid" in anon and "CgMe" not in anon
    assert "BrettPhos" not in case.brief("anonymised", 15) and "yield" in case.brief("named", 15).lower()


@pytest.mark.parametrize("make", [lambda c: RandomSearch(c), lambda c: GPProposer(c, "ei"), lambda c: GPProposer(c, "ucb", 0.5),
                                  lambda c: GPProposer(c, "ei", kind="dft"), lambda c: TPEProposer(c)])
def test_proposers_never_repeat_and_respect_allowed(case, make):
    algo, rng = make(case), np.random.default_rng(3)
    allowed = tuple(frozenset(sorted(s)[: max(1, len(s) // 2)]) for s in case.full_allowed())  # a restricted sub-grid
    history = []
    for _ in range(14):
        r = algo.propose(history, allowed, rng)
        assert r is not None and r not in {h[0] for h in history}
        assert all(level in allowed[j] for j, level in enumerate(r))
        history.append((r, case.yield_of(r)))


def test_proposers_return_none_when_allowed_exhausted(case):
    allowed = tuple(frozenset({0}) for _ in case.shape)
    history = [((0,) * 5, case.yield_of((0,) * 5))]
    assert RandomSearch(case).propose(history, allowed, np.random.default_rng(0)) is None


def test_tpe_ignores_history_outside_allowed(case):
    rng = np.random.default_rng(0)
    history = [(r, case.yield_of(r)) for r in case.recipes()[:6]]
    allowed = tuple(frozenset({1, 2}) if j == 0 else s for j, s in enumerate(case.full_allowed()))
    r = TPEProposer(case).propose(history, allowed, rng)
    assert r[0] in {1, 2}


def test_decision_events_carry_true_yields_of_every_option(case):
    res = run_episode(team(case))
    decisions = [e for e in res.events if e["type"] == "decision"]
    assert len(decisions) == 15
    for e in decisions:
        assert all(o["true_yield"] == case.yield_of(tuple(o["recipe"])) for o in e["options"])
        assert e["best_option_yield"] == max(o["true_yield"] for o in e["options"])
        assert math.isclose(e["regret"], e["best_option_yield"] - e["chosen_yield"])
        assert {"best_so_far_before", "best_so_far_after", "history", "who_decided", "probabilities"} <= set(e)
        assert all(k in e for k in ("run_id", "case_id", "seed", "view", "round", "budget_left"))
    multi = [e for e in decisions if len(e["options"]) > 1]
    assert multi and all(abs(sum(e["probabilities"].values()) - 1) < 1e-9 for e in multi)
    assert any(e["type"] == "strategist" and e["stated_reasoning"].startswith("[scripted]") for e in res.events)
    assert any(e["type"] == "hypothesis" for e in res.events)
    final = res.events[-1]
    assert final["type"] == "final" and final["experiments_used"] == 15 and final["model_cost_usd"] == 0


def test_same_seed_identical_jsonl_and_different_seed_differs(case, tmp_path):
    paths = []
    for i, seed in enumerate((7, 7, 8)):
        res = run_episode(team(case, seed=seed))
        p = tmp_path / f"{i}.jsonl"
        res.recorder.write(p)
        paths.append(p.read_bytes())
    assert paths[0] == paths[1] and paths[0] != paths[2]
    assert all(json.loads(line) for line in paths[0].decode().splitlines())


@pytest.mark.parametrize("budget", [5, 15])
def test_episode_uses_exactly_budget_and_never_repeats(case, budget):
    for mode in ("team", "random", "algorithm-only:gp-ei", "algorithm-only:tpe"):
        res = run_episode(team(case, budget=budget, mode=mode))
        recipes = [r for r, _ in res.history]
        assert len(recipes) == budget == len(set(recipes))


def test_named_and_anonymised_views_differ_only_in_text(case):
    a, b = run_episode(team(case, view="named")), run_episode(team(case, view="anonymised"))
    assert a.history == b.history
    ta = next(e for e in a.events if e["type"] == "decision")["options"][0]["text"]
    tb = next(e for e in b.events if e["type"] == "decision")["options"][0]["text"]
    assert ta != tb and "Ligand A" not in ta


def test_overrule_and_restrict_are_applied(case):
    class Bossy:
        source = "scripted"

        def consult(self, s):
            from forge_lab.strategist import ListenTo, StrategistTurn
            acts = [ListenTo("random")] if not s.history else [Restrict("ligand", [0, 1]), Overrule([2, 2, 2, 1, 1], "test")]
            return StrategistTurn("bossy", acts, "scripted")
    cfg = team(case, budget=8, strategist=Bossy(), checkpoint=lambda n: n in (0, 3))
    res = run_episode(cfg)
    dec = [e for e in res.events if e["type"] == "decision"]
    assert any("strategist-overrule" in o["proposed_by"] for e in dec for o in e["options"])
    assert all(r[0] in (0, 1) for r, _ in res.history[3:] if r != (2, 2, 2, 1, 1))


def test_action_roundtrip_and_codex_interface(case):
    a = Hypothesis("H9", "s", "t", "ligand", 3)
    assert action_from_dict(json.loads(json.dumps(action_to_dict(a)))) == a
    st = StrategistState(case, "anonymised", 15, [((0, 0, 0, 0, 0), 5.0)], case.full_allowed(), ["gp-ei"], 1.96, {}, ["gp-ei"])
    cs = CodexStrategist()
    prompt = cs.prompt(st)
    assert "Ligand: A, B, C" in prompt and "BrettPhos" not in prompt
    turn = cs.parse('noise {"reasoning": "r", "actions": [{"type": "set_kappa", "value": 0.5}, {"type": "stop"}]} tail')
    assert turn.source == "codex" and [x.kind for x in turn.actions] == ["set_kappa", "stop"]
    with pytest.raises(NotImplementedError):
        cs.consult(st)


# ---- JEV (mocked HTTP) ------------------------------------------------------------------------------
def _q(name="next_experiment"):
    return Question(name, "pick", {"a": "first", "b": "second"}, {"x": 1})


def _ok_body(qs, probs=None):
    probs = probs or {"a": 0.7, "b": 0.3}
    return {"model": JEV_MODEL, "usage": {"input_tokens": 1000, "output_tokens": 5},
            "answers": {q.name: {"type": "choice", "choice": "a", "probabilities": probs, "confidence": 0.6} for q in qs}}


def test_jev_body_shape_and_context_not_leaked():
    q1 = _q()
    q1.context = {"secret": "yields"}
    body = jev_request([q1, _q("standing")])
    assert body["model"] == "jev-1.13.0" and set(body["questions"]) == {"next_experiment", "standing"}
    assert body["questions"]["standing"] == {"type": "choice", "instructions": "pick", "criteria": {"a": "first", "b": "second"}}
    assert "secret" not in json.dumps(body)


def test_jev_response_validation():
    qs = [_q()]
    ans = jev_response(_ok_body(qs), qs)["next_experiment"]
    assert ans.choice == "a" and ans.source == "jev" and ans.cost_usd == pytest.approx(1000 * 0.042e-6)
    for bad in (_ok_body(qs, {"a": 0.5, "b": 0.3}), _ok_body(qs, {"a": 1.0}), _ok_body(qs, {"a": 1.2, "b": -0.2})):
        with pytest.raises(ValueError):
            jev_response(bad, qs)
    body = _ok_body(qs)
    body["answers"]["next_experiment"]["choice"] = "zzz"
    with pytest.raises(ValueError):
        jev_response(body, qs)
    body = _ok_body(qs)
    body["model"] = "other"
    with pytest.raises(ValueError):
        jev_response(body, qs)


def test_jev_decision_uses_transport_and_requires_key(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        JEVDecision()
    seen = {}

    def transport(url, headers, data):
        seen.update(url=url, auth=headers["Authorization"], body=json.loads(data))
        return json.dumps(_ok_body([_q()])).encode()
    ans = JEVDecision(api_key="k", transport=transport).ask(_q())
    assert ans.choice == "a" and seen["url"] == JEV_ENDPOINT and seen["auth"] == "Bearer k"


# ---- scripted decision and branching ---------------------------------------------------------------
def test_scripted_decision_is_labelled_and_normalised(case):
    hist = [[list(r), case.yield_of(r)] for r in case.recipes()[:5]]
    recipes = {f"o{i}": list(r) for i, r in enumerate(case.recipes()[10:14])}
    q = Question("q", "i", {k: k for k in recipes}, {}, {"recipes": recipes, "history": hist, "budget_left": 10, "budget": 15, "seed": 1})
    a = ScriptedDecision(case).ask(q)
    assert a.source == "scripted" and a.cost_usd == 0 and math.isclose(sum(a.probabilities.values()), 1)


def test_branch_replays_prefix_and_returns_distributions(case):
    base = team(case, seed=1)
    rec = run_episode(base).events
    res = branch(rec, base, 5, second_choice(rec, 5), n_seeds=3)
    assert len(res.original) == len(res.branch) == 3
    res2 = branch(rec, base, 5, InsertAction(5, scout_action(case, [], "ligand")), n_seeds=2)
    assert len(res2.branch) == 2
    # a fork must leave the prefix (through round k) untouched
    forked = run_episode(replace(base, fork=(5, 0)))
    assert forked.history[:5] == run_episode(base).history[:5]
    with pytest.raises(ValueError):
        branch(rec, team(case, seed=2), 5, second_choice(rec, 5), n_seeds=1)
