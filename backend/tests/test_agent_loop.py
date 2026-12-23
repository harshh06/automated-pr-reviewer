from types import SimpleNamespace

import pytest

import agents.agent as agent
from agents.agent import MAX_TOOL_ROUNDS, call_llm_node, should_continue, tool_rounds_used
from shared.tracing import end_trace, format_summary, start_trace


def tool_request(name="read_file"):
    return {"role": "assistant", "tool_calls": [{"name": name, "args": {}}]}


def tool_result(name="read_file"):
    return {"role": "tool", "tool_name": name, "content": "..."}


def history_with_rounds(n):
    msgs = [{"role": "user", "content": "review this"}]
    for _ in range(n):
        msgs += [tool_request(), tool_result()]
    return msgs


@pytest.fixture
def fake_llm(monkeypatch):
    """Replace the real LLM call; record what tool_mode each call used."""
    calls = []

    def fake_call_llm(messages, tools, agent="-", tool_mode=None):
        calls.append({"agent": agent, "tool_mode": tool_mode, "n_tools": len(tools)})
        return SimpleNamespace(function_calls=None, text="final review", candidates=None)

    monkeypatch.setattr(agent, "call_llm", fake_call_llm)
    return calls


def test_tool_rounds_used_counts_only_tool_requests():
    msgs = history_with_rounds(3) + [{"role": "assistant", "content": "text answer"}]
    assert tool_rounds_used(msgs) == 3
    assert tool_rounds_used([{"role": "user", "content": "hi"}]) == 0


def test_under_budget_model_may_use_tools(fake_llm):
    state = {"messages": history_with_rounds(MAX_TOOL_ROUNDS - 1), "domain": "Security"}
    call_llm_node(state)
    assert fake_llm[-1]["tool_mode"] is None  # AUTO
    assert fake_llm[-1]["n_tools"] > 0


def test_at_budget_tools_are_forbidden(fake_llm):
    state = {"messages": history_with_rounds(MAX_TOOL_ROUNDS), "domain": "Security"}
    out = call_llm_node(state)
    assert fake_llm[-1]["tool_mode"] == "NONE"
    assert out["messages"][-1] == {"role": "assistant", "content": "final review"}


def test_budget_hit_is_recorded_in_trace(fake_llm):
    trace = start_trace()
    call_llm_node({"messages": history_with_rounds(MAX_TOOL_ROUNDS), "domain": "Quality"})
    end_trace()
    summary = trace.summary()
    assert summary["totals"]["tool_budget_reached"] == ["Quality"]
    assert "tool budget reached by Quality" in format_summary(summary)


def test_should_continue_routes_on_last_message():
    assert should_continue({"messages": history_with_rounds(1)[:-1]}) == "tool"
    assert should_continue({"messages": [{"role": "assistant", "content": "done"}]}) == agent.END


def test_budget_stays_well_below_langgraph_recursion_limit():
    # Each tool round is 2 graph steps (llm + tool), plus the final llm step.
    assert 2 * MAX_TOOL_ROUNDS + 1 < 25
