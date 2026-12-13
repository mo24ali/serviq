from fastapi.testclient import TestClient

from serviq.inference import api


def test_health_reports_selected_backend():
    response = TestClient(api.app).get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "engine" in response.json()


def test_chat_rejects_unsupported_role_before_loading():
    response = TestClient(api.app).post("/chat", json={"messages": [{"role": "tool", "content": "x"}]})
    assert response.status_code == 422
