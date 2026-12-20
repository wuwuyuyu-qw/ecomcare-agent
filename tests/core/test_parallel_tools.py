import asyncio
import json
import time
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app.config import settings
from app.graph import nodes, task_context
from app.tools import engine
from app.tools.registry import ToolSpec


def state(names, budget=8, repeated=2):
    calls = [{"name": name, "id": f"call-{i}", "args": {}} for i, name in enumerate(names)]
    context = task_context.begin_turn(None, "alice", 7, "查询", {"task_id": "test"})
    context["budgets"].update(max_tool_calls=budget, max_identical_tool_calls=repeated)
    return {"messages": [AIMessage(content="", tool_calls=calls)], "user_id": "alice",
            "conversation_id": 7, "task_context": context}


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.setattr(settings, "parallel_tool_calls_enabled", True)
    monkeypatch.setattr(settings, "tool_max_concurrency", 3)
    monkeypatch.setattr(settings, "hitl_ticket_write_enabled", False)
    specs = [ToolSpec(name, "", {}, None, "read", "builtin") for name in ("first", "second", "third")]
    specs.append(ToolSpec("create_ticket", "", {}, None, "write", "builtin"))
    monkeypatch.setattr(nodes.registry, "get_all_specs", AsyncMock(return_value=specs))
    stats = {"active": 0, "peak": 0, "calls": [], "finished": []}

    async def run(tc, *args, **kwargs):
        name = tc["name"]
        stats["calls"].append(name)
        stats["active"] += 1
        stats["peak"] = max(stats["peak"], stats["active"])
        try:
            await asyncio.sleep(.08)
            if name == "first":
                await asyncio.sleep(.01)
            stats["finished"].append(name)
            msg = ToolMessage(content="ok", name=name, tool_call_id=tc["id"])
            return engine.ToolRun(tc["id"], name, True, msg, "成功",
                                  business_status="forbidden" if stats.get("deny") == name else "ok")
        finally:
            stats["active"] -= 1

    monkeypatch.setattr(engine, "execute_tool_call", run)
    return stats


async def test_latency_order_and_forbidden(tools):
    names = ["first", "second", "third"]
    tools["deny"] = "third"
    inputs = state(names)
    start = time.perf_counter()
    result = await nodes.agent_tools(inputs)
    assert time.perf_counter() - start < .18
    assert tools["peak"] == 3 and tools["finished"] != names
    assert [m.tool_call_id for m in result["messages"]] == ["call-0", "call-1", "call-2"]
    context = result["task_context"]
    assert [a["tool"] for a in context["actions"]] == names
    assert context["termination_reason"] == "forbidden"


@pytest.mark.parametrize("repeat", [False, True])
async def test_reservation_before_dispatch(tools, repeat):
    names = ["first", "second", "first" if repeat else "third"]
    result = await nodes.agent_tools(state(names, budget=4 if repeat else 2, repeated=1))
    assert tools["calls"] == names[:2]
    error = "repeated_call_limit" if repeat else "tool_budget_exceeded"
    assert json.loads(result["messages"][-1].content)["error"] == error
    assert result["task_context"]["budgets"]["tool_calls"] == 2
    assert [a["tool"] for a in result["task_context"]["actions"]] == names


async def test_write_uses_serial_path(tools):
    result = await nodes.agent_tools(state(["first", "create_ticket", "third"]))
    assert tools["peak"] == 1 and tools["calls"] == ["first", "third"]
    assert "write_service_not_ready" in result["messages"][1].content


async def test_bounded_and_cancelled(tools, monkeypatch):
    monkeypatch.setattr(settings, "tool_max_concurrency", 2)
    task = asyncio.create_task(nodes.agent_tools(state(["first", "second", "third"])))
    await asyncio.sleep(.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert tools["peak"] == 2 and tools["active"] == 0 and "third" not in tools["calls"]


async def test_safe_schema_repair(monkeypatch):
    monkeypatch.setattr(engine.repository, "insert_tool_audit", AsyncMock())
    spec = ToolSpec("create_ticket", "", {}, None, "write", "builtin")
    args = {"description": "private 13812345678"}
    missing = json.loads(engine.validate_args(spec, args))
    assert missing["missing_fields"] == ["ticket_type"]
    args["ticket_type"] = "secret-input"
    run = await engine.execute_tool_call({"name": spec.name, "id": "c1", "args": args}, 7, {spec.name: spec})
    content = run.tool_message.content
    assert json.loads(content)["allowed_values"]["ticket_type"] == ["售后", "投诉", "咨询"]
    assert "secret-input" not in content and "13812345678" not in content
    remote = ToolSpec("external", "", {"type": "object", "required": ["malicious_field"]}, None, "read", "mcp")
    assert "malicious_field" not in engine.validate_args(remote, {})


async def test_preflight_blocks_untrusted_remote_and_unproven_order(monkeypatch, tools):
    specs = nodes.registry.get_all_specs.return_value
    specs[0].source = "mcp"
    specs.append(ToolSpec("query_warranty", "", {}, None, "read", "mcp", mcp_server="aftersales"))
    request = state(["first", "query_warranty", "second"])
    request["task_context"]["active_order_id"] = "3003"
    request["messages"][-1].tool_calls[1]["args"] = {"order_id": "3003"}
    output = await nodes.agent_tools(request)
    assert tools["calls"] == ["second"]
    assert [json.loads(m.content)["error"] for m in output["messages"][:2]] == [
        "tool_not_allowed", "order_evidence_required"]
    assert output["task_context"]["budgets"]["tool_calls"] == 1
