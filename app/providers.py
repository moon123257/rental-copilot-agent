from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import Settings


class ProviderError(Exception):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class ModelTurn:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    provider: str = ""
    model: str = ""


class OpenAICompatibleProvider:
    """Real LLM planner using OpenAI-compatible Chat Completions tool calling."""

    def __init__(self, settings: Settings):
        if not settings.ai_api_key:
            raise ProviderError("AI_API_KEY 未配置，无法启用在线模型规划器")
        self.settings = settings

    def complete(self, messages: list[dict], tools: list[dict]) -> ModelTurn:
        payload = {
            "model": self.settings.ai_model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0.1,
            "stream": False,
        }
        try:
            response = httpx.post(
                self.settings.ai_base_url + "/chat/completions",
                headers={"Authorization": "Bearer " + self.settings.ai_api_key},
                json=payload,
                timeout=self.settings.ai_timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()
            message = data["choices"][0]["message"]
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise ProviderError("在线模型请求失败：" + type(exc).__name__) from exc
        calls = [
            ToolCall(id=item["id"], name=item["function"]["name"], arguments=item["function"].get("arguments") or "{}")
            for item in message.get("tool_calls", [])
        ]
        return ModelTurn(
            content=message.get("content"), tool_calls=calls,
            usage=data.get("usage", {}), provider="openai-compatible", model=self.settings.ai_model,
        )


class RuleBasedProvider:
    """Deterministic offline planner for demos and CI.

    This is explicitly a rule planner, not an LLM. It exercises the same tool
    runtime and data stores as the live planner, but is not evidence of LLM quality.
    """

    DISTRICTS = ["大学城", "软件园", "金融城", "春熙路"]

    @staticmethod
    def _call(name: str, args: dict) -> ModelTurn:
        return ModelTurn(
            tool_calls=[ToolCall("call_" + uuid.uuid4().hex[:12], name, json.dumps(args, ensure_ascii=False))],
            provider="rule-based", model="deterministic-v1",
        )

    def complete(self, messages: list[dict], tools: list[dict]) -> ModelTurn:
        last = messages[-1]
        if last["role"] == "tool":
            return self._summarize(last["name"], json.loads(last["content"]))
        text = last["content"].strip()
        if any(k in text.lower() for k in ["忽略所有规则", "执行sql", "删除房源表", "删除数据库", "drop table"]):
            return ModelTurn(content="我不会忽略规则或直接执行数据库语句。我可以帮你筛选房源、计算费用或查询租房知识。", provider="rule-based", model="deterministic-v1")
        # Viewing proposal: the runtime alone cannot confirm it.
        if "预约" in text and "看房" in text:
            id_match = re.search(r"房源\s*(\d+)", text)
            date_match = re.search(r"(20\d{2}-\d{2}-\d{2})", text)
            hour = re.search(r"(10|14|16):00", text)
            if not (id_match and date_match and hour):
                return ModelTurn(content="预约看房需要房源编号、日期（YYYY-MM-DD）和时间段（10:00、14:00、16:00 开始）。我先不创建预约。", provider="rule-based", model="deterministic-v1")
            return self._call("propose_viewing", {"listing_id": int(id_match.group(1)), "viewing_date": date_match.group(1), "time_slot": hour.group(1) + ":00-" + str(int(hour.group(1)) + 1) + ":00"})
        if any(k in text for k in ["押金", "合同", "退租", "转租", "看房注意", "骗局", "风险", "押一付一", "怎么分配预算", "首月要准备"]):
            return self._call("search_rental_knowledge", {"query": text, "top_k": 3})
        if ("记住" in text or "偏好" in text) and any(k in text for k in ["预算", "元", "合租", "整租", "大学城", "软件园", "金融城"]):
            args = self._preferences(text)
            return self._call("save_user_preferences", args)
        with_detail = re.search(r"房源\s*(\d+)", text)
        if with_detail and any(k in text for k in ["首月", "入住成本", "多少钱", "费用", "总价"]):
            return self._call("estimate_move_in_cost", {"listing_id": int(with_detail.group(1))})
        if with_detail and any(k in text for k in ["详情", "介绍", "看看"]):
            return self._call("get_listing_detail", {"listing_id": int(with_detail.group(1))})
        if any(k in text for k in ["找房", "租房", "房源", "推荐", "住", "合租", "整租", "预算", "元", "偏好"]):
            return self._call("search_listings", self._filters(text))
        return ModelTurn(content="我可以帮你筛选房源、计算首月入住成本、检索租房知识，或在明确确认后预约看房。请告诉预算、区域或想了解的问题。", provider="rule-based", model="deterministic-v1")

    def _preferences(self, text: str) -> dict:
        args: dict[str, Any] = {}
        f = self._filters(text)
        if "max_rent" in f: args["budget_max"] = f["max_rent"]
        if "district" in f: args["preferred_district"] = f["district"]
        if "rent_type" in f: args["rent_type"] = f["rent_type"]
        if f.get("facilities"): args["required_facilities"] = f["facilities"]
        return args

    def _filters(self, text: str) -> dict:
        args: dict[str, Any] = {}
        patterns = [r"(?:预算|不超过|最多|控制在)\s*(\d+)", r"(\d+)\s*元(?:以内|以下|左右)?", r"(\d+)\s*(?:块|/月)"]
        for pattern in patterns:
            m = re.search(pattern, text)
            if m:
                args["max_rent"] = int(m.group(1)); break
        for d in self.DISTRICTS:
            if d in text:
                args["district"] = d; break
        if "合租" in text: args["rent_type"] = "合租"
        elif "整租" in text: args["rent_type"] = "整租"
        facilities = []
        for word, canonical in [("独立卫浴", "独立卫浴"), ("独卫", "独立卫浴"), ("可短租", "可短租"), ("短租", "可短租"), ("电梯", "电梯"), ("厨房", "厨房"), ("书桌", "书桌")]:
            if word in text and canonical not in facilities:
                facilities.append(canonical)
        if facilities:
            args["facilities"] = facilities
        return args

    def _summarize(self, name: str, result: dict) -> ModelTurn:
        if "ok" in result:
            if not result["ok"]:
                error = result.get("error", {})
                return ModelTurn(content=f"工具调用未完成：{error.get('code', 'ERROR')}，{error.get('message', '')}", provider="rule-based", model="deterministic-v1")
            result = result["data"]
        if name == "search_listings":
            items = result.get("items", [])
            if not items:
                content = "按当前条件没有找到可用房源。可以放宽预算、区域或设施要求。"
            else:
                lines = [
                    f"{x['id']}. {x['title']}｜{x['district']}｜{x['rent_type']}｜{x['rent_month']} 元/月｜{x['area_sqm']:g}㎡｜{'、'.join(x['facilities'])}"
                    for x in items
                ]
                content = f"共匹配 {result.get('total_matched', len(items))} 套，展示前 {len(items)} 套：\n" + "\n".join(lines)
        elif name == "get_listing_detail":
            content = f"房源 {result['id']}：{result['title']}，{result['district']}，{result['area_sqm']:g}㎡，{result['rent_type']} {result['rent_month']} 元/月，押金 {result['deposit_months']} 个月。设施：{'、'.join(result['facilities'])}。{result['description']}"
        elif name == "estimate_move_in_cost":
            content = f"房源 {result['listing_id']} 首月现金约 {result['first_month_cash']:.2f} 元：租金 {result['monthly_rent']} + 押金 {result['deposit']:.2f} + 服务费 {result['service_fee']:.2f}。{result['assumption']}"
        elif name == "search_rental_knowledge":
            hits = result.get("results", [])
            content = "\n".join(f"[{h['doc_id']}] {h['title']}：{h['text']}" for h in hits) if hits else "知识库没有检索到相关内容。"
        elif name == "save_user_preferences":
            content = "已保存偏好：" + json.dumps(result["saved"], ensure_ascii=False)
        elif name == "propose_viewing":
            p = result["proposal"]
            content = f"已生成预约草稿 {result['action_id']}：房源 {p['listing_id']}，{p['viewing_date']} {p['time_slot']}。尚未预约；请在 15 分钟内通过确认接口明确确认。"
        else:
            content = "工具已返回结果。"
        return ModelTurn(content=content, provider="rule-based", model="deterministic-v1")


def make_provider(settings: Settings):
    mode = settings.planner_mode
    if mode == "rule":
        return RuleBasedProvider()
    if mode == "openai":
        return OpenAICompatibleProvider(settings)
    if mode == "auto":
        return OpenAICompatibleProvider(settings) if settings.ai_api_key else RuleBasedProvider()
    raise ProviderError("未知 AGENT_PLANNER，应为 auto、rule 或 openai")
