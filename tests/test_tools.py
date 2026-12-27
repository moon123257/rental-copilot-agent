from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.db import connect
from app.tools import RentalTools, ToolError


@pytest.fixture
def tools(settings):
    return RentalTools(settings.db_path, Path(__file__).resolve().parents[1] / "knowledge")


def test_search_combines_filters(tools):
    result = tools.search_listings("u1", {"max_rent": 1600, "district": "大学城", "rent_type": "合租", "facilities": ["独立卫浴"]})
    assert [x["id"] for x in result["items"]] == [1]
    assert result["items"][0]["available"] is True


def test_search_rejects_unknown_filter(tools):
    with pytest.raises(ToolError) as exc:
        tools.search_listings("u1", {"sql": "DROP TABLE listings"})
    assert exc.value.code == "INVALID_ARGUMENTS"


def test_move_in_cost_is_exact_for_seeded_listing(tools):
    result = tools.estimate_move_in_cost(1)
    assert result["deposit"] == 1600
    assert result["service_fee"] == 80
    assert result["first_month_cash"] == 3280


def test_knowledge_retrieval_returns_deposit_source(tools):
    result = tools.search_rental_knowledge("押金什么时候可以退", 3)
    assert result["answerable"] is True
    assert result["results"][0]["doc_id"] == "02"
    assert "押金" in result["results"][0]["text"]


def test_preferences_persist_and_fill_missing_search_filters(settings, tools):
    tools.save_user_preferences("u1", "s1", {"budget_max": 1900, "preferred_district": "软件园", "rent_type": "合租", "required_facilities": ["独立卫浴"]})
    result = tools.search_listings("u1", {})
    assert [x["id"] for x in result["items"]] == [5]
    assert result["used_saved_preferences"]["budget_max"] is True


def test_viewing_requires_explicit_confirmation_and_is_idempotent(settings, tools):
    with connect(settings.db_path) as conn:
        conn.execute("INSERT INTO sessions(id,user_id) VALUES ('s1','u1')")
        conn.execute("INSERT INTO runs(id,session_id,user_id,status,planner,input) VALUES ('r1','s1','u1','running','test','test')")
        conn.commit()
    proposal = tools.propose_viewing("u1", "s1", "r1", {"listing_id": 1, "viewing_date": "2027-01-10", "time_slot": "14:00-15:00"})
    assert proposal["status"] == "pending" and proposal["requires_confirmation"] is True
    with connect(settings.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM viewing_requests").fetchone()[0] == 0
    with pytest.raises(ToolError) as exc:
        tools.confirm_action(proposal["action_id"], "another-user")
    assert exc.value.code == "FORBIDDEN"
    first = tools.confirm_action(proposal["action_id"], "u1")
    second = tools.confirm_action(proposal["action_id"], "u1")
    assert first["status"] == "confirmed" and first["already_confirmed"] is False
    assert second["already_confirmed"] is True and second["viewing_request_id"] == first["viewing_request_id"]


def test_expired_action_cannot_be_confirmed(settings, tools):
    with connect(settings.db_path) as conn:
        conn.execute("INSERT INTO sessions(id,user_id) VALUES ('s1','u1')")
        conn.execute("INSERT INTO runs(id,session_id,user_id,status,planner,input) VALUES ('r1','s1','u1','running','test','test')")
        conn.commit()
    p = tools.propose_viewing("u1", "s1", "r1", {"listing_id": 1, "viewing_date": "2027-01-10", "time_slot": "10:00-11:00"})
    past = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    with connect(settings.db_path) as conn:
        conn.execute("UPDATE pending_actions SET expires_at=? WHERE id=?", (past, p["action_id"]))
        conn.commit()
    with pytest.raises(ToolError) as exc:
        tools.confirm_action(p["action_id"], "u1")
    assert exc.value.code == "ACTION_EXPIRED"
