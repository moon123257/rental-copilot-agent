from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .db import connect
from .knowledge import KnowledgeRetriever


class ToolError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class SearchListingsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_rent: int | None = Field(default=None, ge=500, le=100000)
    district: str | None = Field(default=None, max_length=30)
    rent_type: Literal["合租", "整租"] | None = None
    layout: str | None = Field(default=None, max_length=30)
    min_area: float | None = Field(default=None, ge=5, le=500)
    facilities: list[str] = Field(default_factory=list, max_length=8)
    limit: int = Field(default=5, ge=1, le=10)


class ListingArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    listing_id: int = Field(ge=1)


class KnowledgeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=2, max_length=200)
    top_k: int = Field(default=3, ge=1, le=5)


class PreferenceArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    budget_max: int | None = Field(default=None, ge=500, le=100000)
    preferred_district: str | None = Field(default=None, max_length=30)
    rent_type: Literal["合租", "整租"] | None = None
    required_facilities: list[str] = Field(default_factory=list, max_length=8)
    notes: str | None = Field(default=None, max_length=200)


class ProposeViewingArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    listing_id: int = Field(ge=1)
    viewing_date: str
    time_slot: Literal["10:00-11:00", "14:00-15:00", "16:00-17:00"]

    @field_validator("viewing_date")
    @classmethod
    def valid_date(cls, value: str) -> str:
        try:
            date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError("viewing_date must be YYYY-MM-DD") from exc
        return value


class RentalTools:
    def __init__(self, db_path: Path, knowledge_dir: Path):
        self.db_path = db_path
        self.retriever = KnowledgeRetriever(knowledge_dir)

    @staticmethod
    def _listing(row: sqlite3.Row) -> dict:
        item = dict(row)
        item["facilities"] = json.loads(item["facilities"])
        item["available"] = bool(item["available"])
        return item

    def _execute(self, sql: str, params: tuple = ()) -> None:
        with connect(self.db_path) as conn:
            conn.execute(sql, params)
            conn.commit()

    def search_listings(self, user_id: str, args: dict) -> dict:
        try:
            p = SearchListingsArgs.model_validate(args)
        except ValidationError as exc:
            raise ToolError("INVALID_ARGUMENTS", str(exc.errors()[0]["msg"])) from None
        clauses = ["available = 1"]
        params: list[Any] = []
        with connect(self.db_path) as conn:
            saved = {
                row["preference_key"]: json.loads(row["preference_value"])
                for row in conn.execute("SELECT preference_key, preference_value FROM user_preferences WHERE user_id=?", (user_id,))
            }
            max_rent = p.max_rent if p.max_rent is not None else saved.get("budget_max")
            district = p.district if p.district is not None else saved.get("preferred_district")
            rent_type = p.rent_type if p.rent_type is not None else saved.get("rent_type")
            facilities = p.facilities or saved.get("required_facilities", [])
            if max_rent is not None:
                clauses.append("rent_month <= ?"); params.append(max_rent)
            if district:
                clauses.append("district = ?"); params.append(district)
            if rent_type:
                clauses.append("rent_type = ?"); params.append(rent_type)
            if p.layout:
                clauses.append("layout = ?"); params.append(p.layout)
            if p.min_area is not None:
                clauses.append("area_sqm >= ?"); params.append(p.min_area)
            rows = conn.execute(
                "SELECT * FROM listings WHERE " + " AND ".join(clauses) + " ORDER BY rent_month ASC, id ASC",
                params,
            ).fetchall()
        items = []
        for row in rows:
            item = self._listing(row)
            if all(f in item["facilities"] for f in facilities):
                items.append(item)
        return {
            "items": items[: p.limit],
            "total_matched": len(items),
            "applied_filters": {
                "max_rent": max_rent, "district": district, "rent_type": rent_type,
                "layout": p.layout, "min_area": p.min_area, "facilities": facilities,
            },
            "used_saved_preferences": {
                "budget_max": p.max_rent is None and saved.get("budget_max") is not None,
                "preferred_district": p.district is None and saved.get("preferred_district") is not None,
                "rent_type": p.rent_type is None and saved.get("rent_type") is not None,
                "required_facilities": not p.facilities and bool(saved.get("required_facilities")),
            },
        }

    def get_listing_detail(self, listing_id: int) -> dict:
        try:
            p = ListingArgs.model_validate({"listing_id": listing_id})
        except ValidationError as exc:
            raise ToolError("INVALID_ARGUMENTS", "listing_id must be a positive integer") from None
        with connect(self.db_path) as conn:
            row = conn.execute("SELECT * FROM listings WHERE id=?", (p.listing_id,)).fetchone()
        if row is None:
            raise ToolError("LISTING_NOT_FOUND", f"未找到编号为 {listing_id} 的房源")
        return self._listing(row)

    def estimate_move_in_cost(self, listing_id: int) -> dict:
        item = self.get_listing_detail(listing_id)
        rent = item["rent_month"]
        deposit = round(rent * item["deposit_months"], 2)
        service_fee = round(rent * item["service_fee_rate"], 2)
        first_month = round(rent + deposit + service_fee, 2)
        return {
            "listing_id": item["id"], "title": item["title"], "monthly_rent": rent,
            "deposit_months": item["deposit_months"], "deposit": deposit,
            "service_fee_rate": item["service_fee_rate"], "service_fee": service_fee,
            "first_month_cash": first_month,
            "assumption": "首月现金=首月租金+押金+一次性服务费；未计水电、搬家与添置费用。",
        }

    def search_rental_knowledge(self, query: str, top_k: int = 3) -> dict:
        try:
            p = KnowledgeArgs.model_validate({"query": query, "top_k": top_k})
        except ValidationError as exc:
            raise ToolError("INVALID_ARGUMENTS", str(exc.errors()[0]["msg"])) from None
        hits = self.retriever.search(p.query, p.top_k)
        return {
            "query": p.query,
            "results": hits,
            "answerable": bool(hits),
            "note": "仅检索项目内置租房知识文档，不替代合同审查或法律意见。",
        }

    def save_user_preferences(self, user_id: str, session_id: str, args: dict) -> dict:
        try:
            p = PreferenceArgs.model_validate(args)
        except ValidationError as exc:
            raise ToolError("INVALID_ARGUMENTS", str(exc.errors()[0]["msg"])) from None
        data = p.model_dump(exclude_none=True)
        if not data:
            raise ToolError("EMPTY_PREFERENCES", "没有可保存的偏好字段")
        with connect(self.db_path) as conn:
            for key, value in data.items():
                if key == "required_facilities" and not value:
                    continue
                conn.execute(
                    """
                    INSERT INTO user_preferences(user_id, preference_key, preference_value, source_session_id, updated_at)
                    VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(user_id, preference_key) DO UPDATE SET
                    preference_value=excluded.preference_value,
                    source_session_id=excluded.source_session_id,
                    updated_at=CURRENT_TIMESTAMP
                    """,
                    (user_id, key, json.dumps(value, ensure_ascii=False), session_id),
                )
            conn.commit()
        return {"saved": data, "user_id": user_id}

    def propose_viewing(self, user_id: str, session_id: str, run_id: str, args: dict) -> dict:
        try:
            p = ProposeViewingArgs.model_validate(args)
        except ValidationError as exc:
            raise ToolError("INVALID_ARGUMENTS", str(exc.errors()[0]["msg"])) from None
        listing = self.get_listing_detail(p.listing_id)
        if not listing["available"]:
            raise ToolError("LISTING_UNAVAILABLE", "该房源当前不可预约")
        requested = date.fromisoformat(p.viewing_date)
        if requested < datetime.now(timezone.utc).date():
            raise ToolError("DATE_IN_PAST", "看房日期不能早于今天")
        action_id = "act_" + uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc)
        expires = now + timedelta(minutes=15)
        action_args = p.model_dump()
        with connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO pending_actions(id, run_id, session_id, user_id, action_type, args_json, status, created_at, expires_at)
                VALUES (?, ?, ?, ?, 'viewing_request', ?, 'pending', ?, ?)
                """,
                (action_id, run_id, session_id, user_id, json.dumps(action_args, ensure_ascii=False),
                 now.isoformat(), expires.isoformat()),
            )
            conn.commit()
        return {
            "action_id": action_id, "status": "pending", "expires_at": expires.isoformat(),
            "proposal": {"listing_id": listing["id"], "title": listing["title"],
                         "viewing_date": p.viewing_date, "time_slot": p.time_slot},
            "requires_confirmation": True,
            "message": "仅创建待确认预约，尚未写入看房预约。请用户明确确认后再调用确认接口。",
        }

    def confirm_action(self, action_id: str, user_id: str) -> dict:
        now = datetime.now(timezone.utc)
        with connect(self.db_path) as conn:
            row = conn.execute("SELECT * FROM pending_actions WHERE id=?", (action_id,)).fetchone()
            if row is None:
                raise ToolError("ACTION_NOT_FOUND", "待确认操作不存在")
            if row["user_id"] != user_id:
                raise ToolError("FORBIDDEN", "无权确认其他用户的操作")
            if row["status"] == "confirmed":
                result = json.loads(row["result_json"]); result["already_confirmed"] = True
                return result
            if row["status"] != "pending":
                raise ToolError("ACTION_NOT_PENDING", f"当前状态为 {row['status']}，无法确认")
            if datetime.fromisoformat(row["expires_at"]) < now:
                conn.execute("UPDATE pending_actions SET status='expired' WHERE id=?", (action_id,))
                conn.commit()
                raise ToolError("ACTION_EXPIRED", "确认已超过 15 分钟，请重新发起预约")
            args = json.loads(row["args_json"])
            cur = conn.execute(
                "INSERT INTO viewing_requests(action_id, listing_id, user_id, viewing_date, time_slot) VALUES (?, ?, ?, ?, ?)",
                (action_id, args["listing_id"], user_id, args["viewing_date"], args["time_slot"]),
            )
            result = {"action_id": action_id, "status": "confirmed", "viewing_request_id": cur.lastrowid,
                      "listing_id": args["listing_id"], "viewing_date": args["viewing_date"],
                      "time_slot": args["time_slot"], "already_confirmed": False}
            conn.execute("UPDATE pending_actions SET status='confirmed', executed_at=?, result_json=? WHERE id=?",
                         (now.isoformat(), json.dumps(result, ensure_ascii=False), action_id))
            conn.commit()
            return result


TOOL_SCHEMAS = [
    {"type": "function", "function": {"name": "search_listings", "description": "按租金、区域、租赁方式、户型、面积和设施筛选真实房源；已保存偏好会自动补齐未提供条件。", "parameters": {"type": "object", "additionalProperties": False, "properties": {"max_rent": {"type": "integer"}, "district": {"type": "string"}, "rent_type": {"type": "string", "enum": ["合租", "整租"]}, "layout": {"type": "string"}, "min_area": {"type": "number"}, "facilities": {"type": "array", "items": {"type": "string"}}, "limit": {"type": "integer"}}, "required": []}}},
    {"type": "function", "function": {"name": "get_listing_detail", "description": "查询单个房源的完整信息。", "parameters": {"type": "object", "additionalProperties": False, "properties": {"listing_id": {"type": "integer"}}, "required": ["listing_id"]}}},
    {"type": "function", "function": {"name": "estimate_move_in_cost", "description": "计算首月现金支出：首月租金、押金和一次性服务费。", "parameters": {"type": "object", "additionalProperties": False, "properties": {"listing_id": {"type": "integer"}}, "required": ["listing_id"]}}},
    {"type": "function", "function": {"name": "search_rental_knowledge", "description": "检索项目内置的租房预算、押金、合同、看房、风险与解约知识文档。", "parameters": {"type": "object", "additionalProperties": False, "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "save_user_preferences", "description": "当用户明确表达长期租房偏好时保存，供后续会话和搜索使用。", "parameters": {"type": "object", "additionalProperties": False, "properties": {"budget_max": {"type": "integer"}, "preferred_district": {"type": "string"}, "rent_type": {"type": "string", "enum": ["合租", "整租"]}, "required_facilities": {"type": "array", "items": {"type": "string"}}, "notes": {"type": "string"}}, "required": []}}},
    {"type": "function", "function": {"name": "propose_viewing", "description": "创建一个待确认的看房预约草稿。该工具不执行预约，必须由用户通过独立确认接口明确同意。", "parameters": {"type": "object", "additionalProperties": False, "properties": {"listing_id": {"type": "integer"}, "viewing_date": {"type": "string"}, "time_slot": {"type": "string", "enum": ["10:00-11:00", "14:00-15:00", "16:00-17:00"]}}, "required": ["listing_id", "viewing_date", "time_slot"]}}},
]
