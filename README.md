# Rental Copilot Agent

一个面向高校租房场景的 **工具调用型 Agent** 个人实践项目。它不是聊天壳：运行时把模型规划、参数化工具、SQLite 记忆、RAG 检索、人工确认、可观测轨迹与离线评测连接成完整闭环。

> 当前状态：**可运行 MVP，不是生产系统**。下文严格区分已验证能力与【待完成】事项；简历只应引用“已验证”部分。

## 已实现并验证

| 能力 | 实际实现 | 验证证据 |
| --- | --- | --- |
| 多步 Agent 运行时 | ``AgentRuntime`` 循环接受模型工具调用、回填 observation、限制最大步数 | Scripted planner 连续调用 ``search_listings → estimate_move_in_cost → final``；pytest 通过 |
| 真实模型规划器 | ``OpenAICompatibleProvider`` 调用兼容 Chat Completions 的 ``/chat/completions`` 与标准 ``tools`` | 使用 DeepSeek 配置完成一次真实冒烟：模型自主调用 ``search_listings``、``estimate_move_in_cost``，3 步返回答案 |
| 离线规则规划器 | ``RuleBasedProvider``，**是确定性规则，不是大模型** | 用于无密钥演示、CI 与工具链路回归 |
| 结构化找房 | 参数化 SQLite 查询；租金/区域/方式/户型/面积/设施 | 自动化测试与 16 条离线评测 |
| 首月成本工具 | 首月租金 + 押金 + 服务费，返回计算明细 | 房源 1：1600 + 1600 + 80 = 3280；房源 4：2800 + 5600 + 168 = 8568 |
| RAG 知识检索 | 6 份自编租房知识文档、段落分块、字符 n-gram 词频权重检索，返回文档编号 | 押金检索测试；在线评测 T04/T05/T06 命中引用 |
| 结构化长期记忆 | ``user_preferences`` 按用户持久化预算、区域、方式、设施；新会话搜索自动补齐 | ``test_memory_is_reused_in_a_new_session``；在线评测 T08 通过 |
| 高风险操作人工确认 | 模型只能调用 ``propose_viewing`` 创建草稿；统一 API 的独立确认端点才写预约；15 分钟过期、用户归属校验、幂等 | 确认、越权、过期、幂等自动化测试 |
| 工具错误反馈 | 未知工具、非法 JSON、参数错误、无房源都转为 observation，不允许任意 SQL | Scripted 未知工具测试、T11 |
| 可观测事件 | ``runs``、``trace_events`` 记录模型轮次、工具参数、工具结果、最终答案；不保存隐藏推理 | 多步测试校验 8 个事件；``GET /api/v1/traces/{run_id}`` |
| FastAPI | ``/health``、``/api/v1/chat``、确认端点、轨迹查询 | TestClient 接口测试 |
| MCP 只读工具 | FastMCP 暴露 ``search_listings``、``search_rental_knowledge``、``estimate_move_in_cost`` | ``mcp.list_tools()`` 与 ``mcp.call_tool()`` 实际调用成功 |
| 离线评测 | 16 条 JSON 用例，检查工具选择、必要条件、引用、确认门禁、错误码与提示注入拒绝 | 规则规划器 **16/16**；真实模型原始结果 **13/16**，失败项保留 |

测试命令与结果：

```bash
python -m pytest
# 15 passed
```

真实模型只验证了“能规划和调用工具”，不代表 13/16 已满足上线标准，也不代表所有模型都稳定。

## 【待完成】与未宣称的能力

- 【待完成】向量检索、embedding 重排与更大规模知识库；当前只是轻量词频检索，不应在简历写成“向量数据库/RAG 平台”。
- 【待完成】生产级认证、租户隔离、限流、审计防篡改与密钥托管；当前 ``user_id`` 是演示边界。
- 【待完成】真实可约日历/房东通知；当前预约只写本地 SQLite。
- 【待完成】Web 聊天前端、流式输出、Docker 一键部署与 CI。
- 【待完成】OpenTelemetry 等外部可观测平台；当前只写本地事件表。
- 【待完成】真实用户规模化、成功率、QPS、延迟降低等指标；没有数据，不编写此类数字。
- 【待完成】在线评测 T01/T03 的关键词规则校准、T16 澄清策略与多模型对比；原始 13/16 已保留。
- 【待完成】把更多写操作经 MCP 暴露；目前 MCP 只读是刻意限制。

## 快速开始

```powershell
cd ai-agent-lab/rental-copilot-agent
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

无密钥离线演示默认使用规则规划器：

```powershell
$env:AGENT_PLANNER="rule"
.venv\Scripts\python -m uvicorn app.api:app --port 8000
```

另一个终端：

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/chat -ContentType "application/json" -Body '{"message":"1600元以内找大学城带独立卫浴的合租房"}'
```

启用真实兼容模型：在本地 ``.env`` 设置 ``AGENT_PLANNER=openai``、``AI_BASE_URL``、``AI_API_KEY``、``AI_MODEL``。``.env`` 被忽略，不进入版本控制。

## API 示例

```text
POST /api/v1/chat
{"message":"预约看房 房源1 2027-01-10 14:00","user_id":"u1"}
  → 返回 pending_action_ids，此时 viewing_requests 仍为空

POST /api/v1/actions/{action_id}/confirm
{"user_id":"u1"}
  → 写入预约；重复确认幂等；其他用户确认返回 403

GET /api/v1/traces/{run_id}
  → 查看 run 状态及可观察事件
```

## 项目结构

```text
app/
  api.py          FastAPI 路由
  runtime.py      多步工具调用循环与轨迹
  providers.py    在线 OpenAI 兼容规划器 + 离线规则规划器
  tools.py        Pydantic 参数校验、工具、确认机制
  knowledge.py    轻量检索
  db.py           实际 SQLite DDL
  seed.py         12 条合成演示房源，不含真实个人信息
  mcp_server.py   FastMCP 只读工具服务
knowledge/        6 份自编租房知识文档
eval/             16 条评测用例与运行器
tests/            工具、运行时、API、安全确认测试
docs/             数据库设计、工具接口、评测说明、README 模板
```

## 文档索引

- [数据库设计](docs/数据库设计.md)
- [工具接口定义](docs/工具接口定义.md)
- [评测用例与真实结果](docs/评测说明.md)
- [README 模板与待完成占位规则](docs/README模板.md)

## 数据与安全

- 所有房源与看房安排均为合成演示数据。
- 模型不能执行任意 SQL；筛选通过 Pydantic 白名单参数和参数化查询。
- 预约是高影响写操作，模型只能生成草稿，独立 API 要求同一用户明确确认。
- 本项目输出是租房辅助信息，不构成合同审查或法律意见。
