"""Probability, cost, seed and replay controls independent of benchmark rankings."""
from copy import deepcopy
import json
import math
from statistics import NormalDist
import subprocess
import sys

from fastapi.testclient import TestClient
import numpy as np
import pytest

from causalos import design
from causalos.api import app

client = TestClient(app)


def test_zero_mass_stays_zero_and_tied_extreme_scores_normalize():
    posterior = design.posterior_update([.75, .25, 0, 0], [0, 0, 1, 1], [1] * 4, 1000)
    np.testing.assert_allclose(posterior, [.75, .25, 0, 0])
    assert posterior[2:] == [0, 0]
    assert design.posterior_update([.25] * 4, [0, 0, 1, 1], [1] * 4, 1e12) == [0, 0, .5, .5]
    with pytest.raises(ValueError, match="numerical range"):
        design.posterior_update([.25] * 4, [0, 0, 1, 1], [1] * 4, 1e308)
    with pytest.raises(ValueError):
        design.posterior_update([[1, 0], [0, 0]], [[0, 0]] * 2, [[1, 1]] * 2, 0)


def test_fixed_observation_prior_rows_match_direct_gaussian_density_products():
    state = design.initial_state()
    likelihoods = [1.] * 4
    for action_id in ("a-low", "b-probe", "y-probe", "measurement"):
        action = next(a for a in state["candidates"] if a["id"] == action_id)
        previous = state["query_probability"]
        state = design.step(state, action_id, seed=42)
        observation = state["history"][-1]["observation"]
        for i in range(4):
            likelihoods[i] *= NormalDist(action["mean_predictions"][i],
                                         action["standard_errors"][i]).pdf(observation)
        for row in state["prior_sensitivity"]:
            q = row["prior"]
            weights = [density * (q if i < 2 else 1-q) / 2 for i, density in enumerate(likelihoods)]
            expected = math.fsum(weights[:2]) / math.fsum(weights)
            assert row["posterior"] == pytest.approx(expected, abs=1e-12)
        if action_id in ("b-probe", "measurement"):
            assert state["query_probability"] == pytest.approx(previous, abs=1e-12)


def test_no_fractional_budget_overdraft():
    state = design.initial_state(budget=2 - 5e-10)
    assert "a-low" not in [r["id"] for r in design.recommend(state)["ranked"]]
    with pytest.raises(ValueError, match="budget"):
        design.step(state, "a-low")
    state = design.initial_state(budget=2.4)
    for _ in range(3):
        state = design.step(state, "b-probe")
    assert state["spent"] == 2.4 and state["budget_remaining"] == 0


def test_rewind_restores_the_exact_prefix_and_repeat_and_cli_match():
    initial = client.get("/api/design").json()
    assert client.post("/api/design/rewind", json={"state":initial}).status_code == 422
    first = client.post("/api/design/step", json={"state":initial,"action_id":"a-low"}).json()
    second = client.post("/api/design/step", json={"state":first,"action_id":"b-probe"}).json()
    restored = client.post("/api/design/rewind", json={"state":second}).json()
    assert restored == first
    again = client.post("/api/design/step", json={"state":restored,"action_id":"b-probe"}).json()
    assert again == second
    alternative = client.post("/api/design/step", json={"state":restored,"action_id":"y-probe"}).json()
    assert alternative["history"][0] == first["history"][0]
    assert alternative["posterior"] != second["posterior"]
    assert (alternative["spent"], alternative["budget_remaining"]) == (4.2, 7.8)
    result = subprocess.check_output([
        sys.executable,"-m","causalos.cli","replay","--actions","a-low","y-probe"
    ])
    assert json.loads(result) == {k:v for k,v in alternative.items() if k != "recommendations"}
    exported = client.post("/api/report?format=json", json={"design":alternative})
    assert exported.status_code == 200
    assert exported.json()["experiment"]["prior_sensitivity"] == alternative["prior_sensitivity"]


@pytest.mark.parametrize("family", ["design", "evidence"])
def test_changed_history_budget_and_unrelated_seed_cannot_continue_or_export(family):
    base = "/api/" + family
    initial = client.post(base + "/reset", json={"seed":42}).json()
    first = client.post(base + "/step", json={"state":initial, "action_id":"a-low"}).json()
    assert len(first["history"]) == 1
    assert client.post(base + "/step", json={"state":first,"action_id":"a-low","seed":43}).status_code == 422
    for change in ("spent", "history", "recommendations", "posterior", "claim"):
        candidate = deepcopy(first)
        if change == "spent":
            candidate.update(budget_remaining=12, spent=0)
        elif change == "history":
            candidate["history"][0]["observation"] += 1
        elif change == "recommendations":
            candidate["recommendations"]["selected"] = "unknown"
        elif change == "posterior":
            candidate["posterior"] = initial["posterior"]
        else:
            candidate["claim"] = "unsupported"
        response = client.post(base + "/step", json={"state":candidate,"action_id":"measurement"})
        assert response.status_code == 422, change
        key = "design" if family == "design" else "evidence_design"
        assert client.post("/api/report", json={key:candidate}).status_code == 422
    assert client.post(base + "/step", json={"state":first,"action_id":"measurement"}).status_code == 200


def test_tail_odds_survive_residual_rounding():
    p = np.full(4, .25)
    means = np.repeat([0., 1e-12], 2)
    # For unit variance, log likelihood ratio = x * delta - delta**2/2.
    expected = 1 / (1 + math.exp(-1))
    weights = design.posterior_update(p, means, [1.] * 4, 1e12)
    assert sum(weights[2:]) == pytest.approx(expected, abs=1e-15)
    assert design.posterior_update(p, [0, 0, 1, 1], [1] * 4, 1e16) == [0., 0., .5, .5]
    batch = design._posterior(p, means, np.ones(4), [1e12, 0, -1e12])
    np.testing.assert_allclose(batch[:, 2:].sum(axis=1), [expected, .5, 1 - expected], atol=1e-15, rtol=0)
    assert design.posterior_update([.75, .25, 0, 0], [0, 0, 1, 1], [1] * 4, 1e16) == pytest.approx([.75, .25, 0, 0])


def test_export_requires_the_counterfactual_from_the_current_path():
    initial = client.get("/api/design").json()
    first = client.post("/api/design/step", json={"state":initial, "action_id":"a-low"}).json()
    current = client.post("/api/design/step", json={"state":first, "action_id":"a-high"}).json()
    request = {"observed":{"A":.4,"Y":-.2,"B":0,"Z":0}, "target":"A", "value":1}
    def compare(state):
        response = client.post("/api/counterfactual", json={**request,"state":state})
        assert response.status_code == 200
        return response.json()
    old, fresh = compare(initial), compare(current)
    assert old["posterior_mean_Y"] != fresh["posterior_mean_Y"]
    changed = deepcopy(fresh)
    changed["models"][0]["predicted"]["Y"] += 1
    for fmt in ("json","html"):
        for invalid in (old, changed, {}, {**fresh,"posterior_mean_Y":True}):
            rejected = client.post("/api/report?format=" + fmt,
                                   json={"design":current,"counterfactual":invalid})
            assert rejected.status_code == 422
        assert client.post("/api/report?format=" + fmt, json={"counterfactual":fresh}).status_code == 422
        accepted = client.post("/api/report?format=" + fmt,
                               json={"design":current,"counterfactual":fresh})
        assert accepted.status_code == 200
        if fmt == "json":
            assert accepted.json()["counterfactual"] == fresh
    fake = {**current, "posterior":initial["posterior"]}
    assert client.post("/api/counterfactual", json={**request,"state":fake}).status_code == 422


@pytest.mark.parametrize("scenario", ["nominal","weak_confounding","unseen_negative"])
def test_challenge_reports_require_their_family_and_valid_environment(scenario):
    state = client.post("/api/evidence/reset", json={"scenario":scenario}).json()
    state = client.post("/api/evidence/step", json={"scenario":scenario,"state":state,"action_id":"a-low"}).json()
    nominal = client.get("/api/design").json()
    def export(candidate, environment):
        return client.post("/api/report?format=json", json={"evidence_design":candidate,
                           "reproducibility":{"validity_design":{"environment":environment}}})
    accepted = export(state,scenario)
    assert accepted.status_code == 200
    assert len(accepted.json()["validity_experiment"]["posterior"]) == 8
    for invalid in (None, "", "fork", 0):
        assert export(state,invalid).status_code == 422
        assert export(nominal,invalid).status_code == 422
    assert export(nominal,scenario).status_code == 422
    assert client.post("/api/report", json={"design":state}).status_code == 422
