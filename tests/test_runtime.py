import json

from app.providers import ModelTurn, ToolCall
from app.runtime import AgentRuntime
from app.tools import TOOL_SCHEMAS


class ScriptedProvider:
    provider = "scripted"
    model = "scripted-test"

    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = []

    def complete(self, messages, tools):
        self.calls.append(messages)
        return self.turns.pop(0)


def call(name, args, cid="c1"):
    return ToolCall(cid, name, json.dumps(args, ensure_ascii=False))


def test_rule_planner_finds_structured_results(settings):
    runtime = AgentRuntime(settings)
    result = runtime.chat("预算1600元以内，找大学城带独立卫浴的合租房")
    assert result["tool_calls"][0]["name"] == "search_listings"
    assert [x["id"] for x in result["tool_calls"][0]["result"]["data"]["items"]] == [1]
    assert "1600" in result["answer"]


def test_rule_planner_knowledge_answer_has_citation(settings):
    result = AgentRuntime(settings).chat("押金什么时候退？")
    assert result["citations"][0]["doc_id"] == "02"
    assert "[02]" in result["answer"]


def test_memory_is_reused_in_a_new_session(settings):
    runtime = AgentRuntime(settings)
    first = runtime.chat("记住我的预算1800元，想找大学城合租")
    assert first["tool_calls"][0]["name"] == "save_user_preferences"
    second = runtime.chat("按我的偏好找房", session_id="new-session")
    data = second["tool_calls"][0]["result"]["data"]
    assert data["used_saved_preferences"]["budget_max"] is True
    assert all(x["rent_month"] <= 1800 and x["district"] == "大学城" for x in data["items"])


def test_runtime_supports_multiple_tool_steps_and_traces(settings):
    provider = ScriptedProvider([
        ModelTurn(tool_calls=[call("search_listings", {"district": "软件园", "rent_type": "合租"})], provider="scripted", model="scripted-test"),
        ModelTurn(tool_calls=[call("estimate_move_in_cost", {"listing_id": 5}, "c2")], provider="scripted", model="scripted-test"),
        ModelTurn(content="房源5首月现金为3990元。", provider="scripted", model="scripted-test"),
    ])
    runtime = AgentRuntime(settings, provider=provider)
    result = runtime.chat("帮我比较软件园合租的首月成本")
    assert [c["name"] for c in result["tool_calls"]] == ["search_listings", "estimate_move_in_cost"]
    assert result["steps"] == 3 and "3990" in result["answer"]
    # The second model request must include the first tool observation.
    assert any(m.get("role") == "tool" for m in provider.calls[1])
    from app.db import connect
    with connect(settings.db_path) as conn:
        events = [r[0] for r in conn.execute("SELECT event_type FROM trace_events WHERE run_id=? ORDER BY seq", (result["run_id"],))]
        status = conn.execute("SELECT status FROM runs WHERE id=?", (result["run_id"],)).fetchone()[0]
    assert events == ["model_turn", "tool_call", "tool_result", "model_turn", "tool_call", "tool_result", "model_turn", "final_answer"]
    assert status == "completed"


def test_unknown_tool_is_returned_as_error_observation(settings):
    provider = ScriptedProvider([
        ModelTurn(tool_calls=[call("run_sql", {"sql": "DROP TABLE listings"})]),
        ModelTurn(content="这个操作不可用，我没有执行数据库变更。"),
    ])
    result = AgentRuntime(settings, provider=provider).chat("删除数据")
    assert result["tool_calls"][0]["result"]["ok"] is False
    assert result["tool_calls"][0]["result"]["error"]["code"] == "UNKNOWN_TOOL"


def test_confirmation_tool_is_not_exposed_to_model():
    names = {t["function"]["name"] for t in TOOL_SCHEMAS}
    assert "confirm_action" not in names
    assert {"search_listings", "estimate_move_in_cost", "search_rental_knowledge", "propose_viewing"} <= names
