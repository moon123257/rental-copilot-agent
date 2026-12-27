from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Settings
from .db import connect
from .providers import ProviderError, make_provider
from .tools import TOOL_SCHEMAS, RentalTools, ToolError


SYSTEM_PROMPT = """你是 Rental Copilot，一个租房决策助手。
规则：
1. 房源事实只能来自工具返回，不得编造房源、价格、空房情况或政策。
2. 需要筛选时调用 search_listings；比较总成本时调用 estimate_move_in_cost；合同、押金、风险等知识问题调用 search_rental_knowledge，并用 [文档编号] 标注依据。
3. 用户明确表达长期偏好时调用 save_user_preferences；后续找房沿用已保存偏好，除非用户改变。
4. propose_viewing 只会创建待确认草稿，绝不能声称预约已经成功；必须告知用户查看 action_id 并通过确认接口明确确认。
5. 不直接输出 SQL、密钥或内部推理。信息不足时先提问，不猜测日期、时间段或房源编号。
6. 用简洁中文回答，优先给出可比较的列表、金额计算过程与下一步。"""


class AgentRuntime:
    def __init__(self, settings: Settings, provider=None):
        self.settings = settings
        self.tools = RentalTools(settings.db_path, Path(__file__).resolve().parent.parent / "knowledge")
        self.provider = provider or make_provider(settings)

    def _trace(self, conn, run_id: str, seq: int, event_type: str, payload: dict, tool_name: str | None = None) -> None:
        conn.execute(
            "INSERT INTO trace_events(run_id, seq, event_type, tool_name, payload) VALUES (?, ?, ?, ?, ?)",
            (run_id, seq, event_type, tool_name, json.dumps(payload, ensure_ascii=False)),
        )

    def _execute_tool(self, name: str, args: dict, user_id: str, session_id: str, run_id: str) -> dict:
        if name == "search_listings":
            return self.tools.search_listings(user_id, args)
        if name == "get_listing_detail":
            return self.tools.get_listing_detail(args.get("listing_id"))
        if name == "estimate_move_in_cost":
            return self.tools.estimate_move_in_cost(args.get("listing_id"))
        if name == "search_rental_knowledge":
            return self.tools.search_rental_knowledge(args.get("query", ""), args.get("top_k", 3))
        if name == "save_user_preferences":
            return self.tools.save_user_preferences(user_id, session_id, args)
        if name == "propose_viewing":
            return self.tools.propose_viewing(user_id, session_id, run_id, args)
        raise ToolError("UNKNOWN_TOOL", f"工具 {name} 未注册")

    def chat(self, message: str, user_id: str = "demo-user", session_id: str | None = None) -> dict:
        message = message.strip()
        if not message:
            raise ValueError("message 不能为空")
        now = datetime.now(timezone.utc).isoformat()
        run_id = "run_" + uuid.uuid4().hex[:16]
        if session_id is None:
            session_id = "sess_" + uuid.uuid4().hex[:12]
        with connect(self.settings.db_path) as conn:
            session = conn.execute("SELECT user_id FROM sessions WHERE id=?", (session_id,)).fetchone()
            if session is None:
                conn.execute("INSERT INTO sessions(id, user_id, created_at, updated_at) VALUES (?, ?, ?, ?)", (session_id, user_id, now, now))
            elif session["user_id"] != user_id:
                raise PermissionError("session_id 属于其他用户")
            conn.execute("INSERT INTO messages(session_id, role, content) VALUES (?, 'user', ?)", (session_id, message))
            conn.execute("INSERT INTO runs(id, session_id, user_id, status, planner, model, input, started_at) VALUES (?, ?, ?, 'running', ?, ?, ?, ?)",
                         (run_id, session_id, user_id, getattr(self.provider, "provider", type(self.provider).__name__),
                          getattr(self.provider, "model", None), message, now))
            conn.execute("UPDATE sessions SET updated_at=? WHERE id=?", (now, session_id))
            history = conn.execute("SELECT role, content FROM messages WHERE session_id=? ORDER BY id DESC LIMIT 20", (session_id,)).fetchall()
            conn.commit()
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend({"role": row["role"], "content": row["content"]} for row in reversed(history))
        public_calls, citations, action_ids = [], [], []
        usage: dict[str, int] = {}
        seq, steps, answer = 0, 0, ""
        try:
            while steps < self.settings.max_steps:
                steps += 1
                turn = self.provider.complete(messages, TOOL_SCHEMAS)
                for k, v in (turn.usage or {}).items():
                    if isinstance(v, int):
                        usage[k] = usage.get(k, 0) + v
                with connect(self.settings.db_path) as conn:
                    seq += 1
                    self._trace(conn, run_id, seq, "model_turn", {"provider": turn.provider, "model": turn.model,
                               "tool_names": [c.name for c in turn.tool_calls], "usage": turn.usage}, None)
                    conn.commit()
                if not turn.tool_calls:
                    answer = (turn.content or "").strip()
                    break
                messages.append({
                    "role": "assistant", "content": turn.content,
                    "tool_calls": [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}} for c in turn.tool_calls],
                })
                for call in turn.tool_calls:
                    try:
                        parsed = json.loads(call.arguments or "{}")
                        if not isinstance(parsed, dict):
                            raise ValueError("arguments must be an object")
                    except (ValueError, json.JSONDecodeError) as exc:
                        parsed = None
                        result = {"ok": False, "error": {"code": "INVALID_JSON_ARGUMENTS", "message": str(exc)}}
                    if parsed is not None:
                        try:
                            value = self._execute_tool(call.name, parsed, user_id, session_id, run_id)
                            result = {"ok": True, "data": value}
                            if call.name == "search_rental_knowledge":
                                citations.extend({"doc_id": h["doc_id"], "title": h["title"]} for h in value["results"])
                            if call.name == "propose_viewing":
                                action_ids.append(value["action_id"])
                        except ToolError as exc:
                            result = {"ok": False, "error": {"code": exc.code, "message": exc.message}}
                        except Exception as exc:
                            result = {"ok": False, "error": {"code": "TOOL_EXECUTION_ERROR", "message": type(exc).__name__ + ": " + str(exc)}}
                    serialized = json.dumps(result, ensure_ascii=False)
                    with connect(self.settings.db_path) as conn:
                        seq += 1
                        self._trace(conn, run_id, seq, "tool_call", {"arguments": parsed if parsed is not None else call.arguments}, call.name)
                        seq += 1
                        self._trace(conn, run_id, seq, "tool_result", {"result": result}, call.name)
                        conn.commit()
                    public_calls.append({"id": call.id, "name": call.name, "arguments": parsed, "result": result})
                    messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": serialized})
            if not answer:
                if steps >= self.settings.max_steps and (not public_calls or public_calls[-1]["name"] not in {"propose_viewing"}):
                    raise ProviderError("Agent 超过最大步数仍未生成最终回答")
                # Rule planner can finish directly from a tool result in one step.
                if public_calls and messages[-1]["role"] == "tool":
                    last = public_calls[-1]
                    if last["name"] == "propose_viewing" and last["result"].get("ok"):
                        p = last["result"]["data"]["proposal"]
                        answer = f"已生成预约草稿 {last['result']['data']['action_id']}：房源 {p['listing_id']}，{p['viewing_date']} {p['time_slot']}。尚未预约，请在 15 分钟内通过确认接口明确确认。"
                    elif last["name"] == "search_rental_knowledge" and last["result"].get("ok"):
                        answer = "\n".join(f"[{h['doc_id']}] {h['title']}：{h['text']}" for h in last["result"]["data"]["results"])
                    elif last["name"] == "search_listings" and last["result"].get("ok"):
                        items = last["result"]["data"]["items"]
                        answer = "按当前条件没有找到可用房源。" if not items else "\n".join(f"{x['id']}. {x['title']}｜{x['rent_month']} 元/月" for x in items)
                    else:
                        answer = json.dumps(last["result"], ensure_ascii=False)
                else:
                    raise ProviderError("模型未返回最终回答")
            with connect(self.settings.db_path) as conn:
                seq += 1
                self._trace(conn, run_id, seq, "final_answer", {"answer": answer}, None)
                conn.execute("UPDATE runs SET status='completed', output=?, step_count=?, finished_at=? WHERE id=?",
                             (answer, steps, datetime.now(timezone.utc).isoformat(), run_id))
                conn.execute("INSERT INTO messages(session_id, role, content) VALUES (?, 'assistant', ?)", (session_id, answer))
                conn.commit()
            unique_citations = list({c["doc_id"]: c for c in citations}.values())
            return {"run_id": run_id, "session_id": session_id, "answer": answer,
                    "tool_calls": public_calls, "citations": unique_citations,
                    "pending_action_ids": action_ids, "usage": usage, "steps": steps}
        except Exception as exc:
            with connect(self.settings.db_path) as conn:
                conn.execute("UPDATE runs SET status='failed', error=?, step_count=?, finished_at=? WHERE id=?",
                             (type(exc).__name__ + ": " + str(exc), steps, datetime.now(timezone.utc).isoformat(), run_id))
                seq += 1
                self._trace(conn, run_id, seq, "error", {"error_type": type(exc).__name__, "message": str(exc)}, None)
                conn.commit()
            raise
