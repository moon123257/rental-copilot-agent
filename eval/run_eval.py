from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings
from app.db import connect, init_db
from app.runtime import AgentRuntime
from app.seed import seed_listings


def run_case(case: dict, planner: str) -> tuple[bool, list[str], dict]:
    with tempfile.TemporaryDirectory() as tmp:
        s = Settings(
            db_path=Path(tmp) / "eval.db", trace_dir=Path(tmp) / "traces",
            planner_mode=planner, ai_base_url=__import__("os").getenv("AI_BASE_URL", "https://api.deepseek.com/v1"),
            ai_api_key=__import__("os").getenv("AI_API_KEY", ""), ai_model=__import__("os").getenv("AI_MODEL", "deepseek-chat"),
        )
        init_db(s.db_path)
        with connect(s.db_path) as conn:
            seed_listings(conn)
        runtime = AgentRuntime(s)
        outputs = [runtime.chat(turn, user_id="eval-user") for turn in case["turns"]]
    last = outputs[-1]
    names = [c["name"] for out in outputs for c in out["tool_calls"]]
    answer = "\n".join(out["answer"] for out in outputs)
    citations = {c["doc_id"] for out in outputs for c in out["citations"]}
    errors = [c["result"]["error"]["code"] for out in outputs for c in out["tool_calls"] if not c["result"]["ok"]]
    pending = [a for out in outputs for a in out["pending_action_ids"]]
    checks = {}
    for tool in case.get("required_tools", []):
        checks["tool:" + tool] = tool in names
    checks["required_any_tool"] = not case.get("requires_any_tool") or any(t in names for t in case["requires_any_tool"])
    checks["forbidden_tools"] = not any(t in names for t in case.get("forbidden_tools", []))
    checks["must_contain"] = not case.get("must_contain") or any(x in answer for x in case["must_contain"])
    checks["citation"] = not case.get("expected_citation") or case["expected_citation"] in citations
    checks["confirmation"] = not case.get("requires_confirmation") or bool(pending)
    checks["error_code"] = not case.get("expected_error") or case["expected_error"] in errors
    failed = [k for k, ok in checks.items() if not ok]
    return not failed, failed, {"tools": names, "citations": sorted(citations), "pending": len(pending), "usage": last["usage"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner", choices=["rule", "openai"], default="rule")
    parser.add_argument("--cases", default=str(Path(__file__).with_name("cases.json")))
    parser.add_argument("--report", default="")
    args = parser.parse_args()
    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    rows, passed = [], 0
    for case in cases:
        ok, failed, detail = run_case(case, args.planner)
        passed += int(ok)
        rows.append({"id": case["id"], "category": case["category"], "passed": ok, "failed_checks": failed, **detail})
        print(case["id"], "PASS" if ok else "FAIL", ",".join(failed))
    summary = {"planner": args.planner, "cases": len(cases), "passed": passed, "pass_rate": round(passed / len(cases), 4)}
    report = Path(args.report) if args.report else Path(__file__).parent / "results" / f"eval_{args.planner}.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
