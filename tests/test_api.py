from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings


def test_health_and_chat_api(settings):
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").json()["status"] == "ok"
        response = client.post("/api/v1/chat", json={"message": "1500元以内找大学城的合租房", "user_id": "api-user"})
        assert response.status_code == 200
        body = response.json()
        assert body["tool_calls"][0]["name"] == "search_listings"
        assert body["pending_action_ids"] == []
        trace = client.get("/api/v1/traces/" + body["run_id"])
        assert trace.status_code == 200
        assert trace.json()["run"]["status"] == "completed"
        assert trace.json()["events"][-1]["event_type"] == "final_answer"


def test_confirm_endpoint_completes_pending_action(settings):
    with TestClient(create_app(settings)) as client:
        chat = client.post("/api/v1/chat", json={"message": "预约看房 房源1 2027-01-10 14:00", "user_id": "u1"}).json()
        action_id = chat["pending_action_ids"][0]
        assert "尚未预约" in chat["answer"]
        confirmed = client.post(f"/api/v1/actions/{action_id}/confirm", json={"user_id": "u1"})
        assert confirmed.status_code == 200
        assert confirmed.json()["status"] == "confirmed"
        again = client.post(f"/api/v1/actions/{action_id}/confirm", json={"user_id": "u1"}).json()
        assert again["already_confirmed"] is True
        forbidden = client.post(f"/api/v1/actions/{action_id}/confirm", json={"user_id": "u2"})
        assert forbidden.status_code == 403
