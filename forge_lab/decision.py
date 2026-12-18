"""Decision models: answer a multiple-choice question with probabilities. Scripted stand-in and JEV adapter."""
from __future__ import annotations

import json
import math
import os
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from .algorithms import COLD_START, fit_gp
from .cases import Case

JEV_MODEL = "jev-1.13.0"
JEV_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
INPUT_TOKEN_USD = 0.042 / 1_000_000
MAX_INPUT_TOKENS = 64_000
MAX_BODY_BYTES = 24_000


@dataclass
class Question:
    """A multiple-choice question. `options` (key -> description), `state` and `instructions` are what a real
    model sees; `context` is harness-internal (recipes, history, seed) and is never sent to JEV."""
    name: str
    instructions: str
    options: dict[str, str]
    state: dict = field(default_factory=dict)
    context: dict = field(default_factory=dict)


@dataclass
class Answer:
    choice: str
    probabilities: dict[str, float]
    confidence: float
    source: str  # "scripted" or "jev"
    cost_usd: float = 0.0


class DecisionModel(Protocol):
    source: str

    def ask(self, question: Question) -> Answer: ...


def _softmax(x: np.ndarray, tau: float) -> np.ndarray:
    z = (x - x.max()) / tau
    e = np.exp(z)
    return e / e.sum()


def _confidence(p: np.ndarray) -> float:
    """1 - normalised entropy: 1 = certain, 0 = uniform."""
    if len(p) < 2:
        return 1.0
    h = -(p[p > 0] * np.log(p[p > 0])).sum()
    return float(1 - h / math.log(len(p)))


class ScriptedDecision:
    """SCRIPTED stand-in, not a model: softmax over GP mean + beta*sigma, beta decaying linearly with budget left.

    Questions without recipe context (e.g. standing questions) get a uniform answer. Choice is sampled from the
    probabilities with an rng seeded from question.context['seed'] (so it is reproducible and forkable).
    """
    source = "scripted"

    def __init__(self, case: Case, kind: str = "onehot", beta0: float = 2.0, tau: float = 0.5, greedy: bool = False):
        self.case, self.kind, self.beta0, self.tau, self.greedy = case, kind, beta0, tau, greedy

    def ask(self, q: Question) -> Answer:
        keys = list(q.options)
        recipes = q.context.get("recipes")
        history = [(tuple(r), y) for r, y in q.context.get("history", [])]
        rng = np.random.default_rng(q.context.get("seed", 0))
        if not recipes or len(history) < COLD_START:
            p = np.full(len(keys), 1 / len(keys))
        else:
            predict, _ = fit_gp(self.case, history, self.kind)
            m, s = predict(np.array([self.case.index(tuple(recipes[k])) for k in keys]))
            beta = self.beta0 * q.context["budget_left"] / max(q.context["budget"], 1)
            p = _softmax(m + beta * s, self.tau)
        i = int(np.argmax(p)) if self.greedy else int(rng.choice(len(keys), p=p))
        return Answer(keys[i], {k: float(v) for k, v in zip(keys, p)}, _confidence(p), self.source)


# ---- JEV adapter --------------------------------------------------------------------------------
Transport = Callable[[str, dict[str, str], bytes], bytes]


def _urllib_transport(url: str, headers: dict[str, str], data: bytes) -> bytes:
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310 (fixed https endpoint)
        return resp.read()


def jev_request(questions: list[Question]) -> dict:
    """Request body mirroring retro_runner/jev.py:request, with several named questions."""
    state = questions[0].state
    body = {"model": JEV_MODEL, "state": state,
            "questions": {q.name: {"type": "choice", "instructions": q.instructions, "criteria": dict(q.options)}
                          for q in questions}}
    if len(json.dumps(body).encode()) > MAX_BODY_BYTES:
        raise ValueError("JEV request exceeds bounded text size")
    return body


def jev_response(body: dict, questions: list[Question]) -> dict[str, Answer]:
    """Validate exactly like jev.py:response (choice in options, probabilities over all options sum to 1 +-0.02)."""
    if body.get("model") != JEV_MODEL:
        raise ValueError("Unexpected JEV served model")
    usage = body.get("usage", {})
    for key in ("input_tokens", "output_tokens"):
        if type(usage.get(key)) is not int or usage[key] < 0:
            raise ValueError("JEV token usage missing or invalid")
    if usage["input_tokens"] > MAX_INPUT_TOKENS:
        raise ValueError("JEV usage exceeds qualified context bound")
    cost = usage["input_tokens"] * INPUT_TOKEN_USD / len(questions)
    out = {}
    for q in questions:
        answer = body.get("answers", {}).get(q.name, {})
        choice = answer.get("choice")
        if answer.get("type") != "choice" or not isinstance(choice, str) or choice not in q.options:
            raise ValueError(f"JEV answer to {q.name!r} is outside the options")
        probs, conf = answer.get("probabilities", {}), answer.get("confidence")
        if (not isinstance(probs, dict) or set(probs) != set(q.options)
                or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in probs.values())
                or not math.isclose(sum(probs.values()), 1, abs_tol=0.02)
                or type(conf) not in (int, float) or not math.isfinite(conf) or not 0 <= conf <= 1):
            raise ValueError("Invalid JEV probability evidence")
        out[q.name] = Answer(choice, {k: float(v) for k, v in probs.items()}, float(conf), "jev", cost)
    return out


class JEVDecision:
    """Real JEV adapter (not exercised outside mocked tests). Refuses to run without TYPESAFE_API_KEY."""
    source = "jev"

    def __init__(self, api_key: str | None = None, transport: Transport | None = None):
        self.api_key = api_key or os.environ.get("TYPESAFE_API_KEY")
        if not self.api_key:
            raise RuntimeError("TYPESAFE_API_KEY is not set; refusing to run JEVDecision")
        self.transport = transport or _urllib_transport

    def ask_many(self, questions: list[Question]) -> dict[str, Answer]:
        data = json.dumps(jev_request(questions)).encode()
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key}
        return jev_response(json.loads(self.transport(JEV_ENDPOINT, headers, data)), questions)

    def ask(self, question: Question) -> Answer:
        return self.ask_many([question])[question.name]
