"""The shared rule store is read by every proposal, so only staff or the admin change it."""
from fastapi.testclient import TestClient
from starlette.requests import Request

from lacuna import guardrails, server

ADMIN = {"x-admin-token": "test-admin-token"}


def _req(headers: dict) -> Request:
    raw = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
    return Request({"type": "http", "method": "POST", "path": "/", "headers": raw, "query_string": b""})


def test_deleting_a_rule_needs_the_admin_token(monkeypatch, tmp_path):
    monkeypatch.setattr(guardrails, "GUARDRAILS_PATH", tmp_path / "guardrails.json")
    c = TestClient(server.app, base_url="https://lacuna.test")
    assert c.delete("/api/guardrails/anything").status_code == 403
    assert c.delete("/api/guardrails/anything", headers={"x-admin-token": "nope"}).status_code == 403
    assert c.delete("/api/guardrails/no-such-rule", headers=ADMIN).status_code == 404


def test_anonymous_reviews_do_not_teach_shared_rules():
    assert server._may_teach(_req({})) is False
    assert server._may_teach(_req({"x-admin-token": "nope"})) is False
    assert server._may_teach(_req(ADMIN)) is True
