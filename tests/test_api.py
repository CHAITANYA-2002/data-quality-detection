"""The API must accept dirty values as data and reject malformed requests as errors."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from dqd import api
from dqd.schema import HOUSING_SCHEMA


@pytest.fixture(scope="module")
def served(tmp_path_factory, trained, monkeypatch_module):
    """A client backed by a real trained model in a temporary directory."""
    directory = tmp_path_factory.mktemp("artifacts")
    trained.model.save(directory)
    monkeypatch_module.setenv("DQD_ARTIFACTS", str(directory))
    api._load_model.cache_clear()
    yield TestClient(api.app)
    api._load_model.cache_clear()


@pytest.fixture(scope="module")
def monkeypatch_module():
    from _pytest.monkeypatch import MonkeyPatch

    patcher = MonkeyPatch()
    yield patcher
    patcher.undo()


def _record(**overrides) -> dict:
    base = {
        "price": 4340000, "area": 5150, "bedrooms": 3, "bathrooms": 1, "stories": 2,
        "mainroad": "yes", "guestroom": "no", "basement": "no", "hotwaterheating": "no",
        "airconditioning": "yes", "parking": 1, "prefarea": "no",
        "furnishingstatus": "semi-furnished",
    }
    return {**base, **overrides}


def test_health_reports_a_loaded_model(served):
    payload = served.get("/health").json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True


def test_model_endpoint_exposes_provenance(served):
    payload = served.get("/model").json()
    assert payload["model_name"]
    assert payload["n_features"] > 40
    assert 0.0 <= payload["threshold"] <= 1.0


def test_validate_accepts_junk_values_as_data(served):
    """Strictly typing `price` would reject exactly what this service detects."""
    response = served.post("/validate", json={"records": [_record(price="unknown")]})
    assert response.status_code == 200
    payload = response.json()
    assert payload["n_violations"] == 1
    assert payload["by_rule"]["type"] == 1
    assert payload["violations"][0]["column"] == "price"


def test_validate_flags_each_rule(served):
    records = [
        _record(price=None),
        _record(area=-1),
        _record(mainroad="maybe"),
        _record(bathrooms=4, bedrooms=2),
        _record(),
    ]
    payload = served.post("/validate", json={"records": records}).json()
    assert payload["by_rule"]["null"] == 1
    assert payload["by_rule"]["range"] == 1
    assert payload["by_rule"]["category"] == 1
    assert payload["by_rule"]["cross_field"] == 1
    assert payload["n_violations"] == 4


def test_detect_returns_an_explanation_per_record(served):
    records = [_record(), _record(price="###")]
    payload = served.post("/detect", json={"records": records}).json()
    assert payload["n_records"] == 2
    assert payload["results"][1]["verdict"] == "rule_violation"
    assert "type" in payload["results"][1]["rules_fired"]
    assert payload["results"][0]["rules_fired"] == []


def test_detect_honours_a_threshold_override(served):
    records = [_record()]
    strict = served.post("/detect", json={"records": records, "threshold": 1.0}).json()
    permissive = served.post("/detect", json={"records": records, "threshold": 0.0}).json()
    assert strict["n_defective"] == 0
    assert permissive["n_defective"] == 1


def test_duplicate_scoping_can_be_disabled(served):
    records = [_record(), _record()]
    with_check = served.post("/detect", json={"records": records}).json()
    without = served.post("/detect", json={"records": records, "check_duplicates": False}).json()
    assert with_check["results"][0]["rule_violation"] is True
    assert without["results"][0]["rule_violation"] is False


def test_missing_keys_are_a_request_error_not_a_defect(served):
    incomplete = _record()
    incomplete.pop("price")
    assert served.post("/detect", json={"records": [incomplete]}).status_code == 422


def test_unknown_keys_are_rejected(served):
    assert served.post("/detect", json={"records": [_record(extra=1)]}).status_code == 422


def test_empty_and_oversized_batches_are_rejected(served):
    assert served.post("/detect", json={"records": []}).status_code == 422
    assert served.post(
        "/detect", json={"records": [_record()] * (api.MAX_RECORDS + 1)}
    ).status_code == 422


def test_record_model_covers_every_contract_column():
    assert set(api.HousingRecord.model_fields) == set(HOUSING_SCHEMA.columns)


def test_detect_without_a_model_returns_503(tmp_path, monkeypatch):
    monkeypatch.setenv("DQD_ARTIFACTS", str(tmp_path / "empty"))
    api._load_model.cache_clear()
    client = TestClient(api.app)
    try:
        assert client.post("/detect", json={"records": [_record()]}).status_code == 503
        assert client.get("/health").json()["model_loaded"] is False
    finally:
        api._load_model.cache_clear()
