import json
from types import SimpleNamespace

import pytest

from agents.llm_client import usage_tokens
from shared.tracing import Trace, end_trace, format_summary, llm_cost, record, start_trace


@pytest.fixture(autouse=True)
def no_active_trace():
    end_trace()
    yield
    end_trace()


def test_llm_cost_known_model():
    # flash-lite: $0.10 / 1M in, $0.40 / 1M out
    assert llm_cost("gemini-2.5-flash-lite", 1_000_000, 1_000_000) == pytest.approx(0.50)
    assert llm_cost("gemini-2.5-flash-lite", 2_000, 500) == pytest.approx(0.0004)


def test_llm_cost_unknown_model_is_none():
    assert llm_cost("some-new-model", 1000, 1000) is None


def test_record_without_trace_is_noop():
    record("llm", agent="Security")  # must not raise


def test_trace_writes_one_json_line_per_event(tmp_path):
    path = tmp_path / "runs" / "x.trace.jsonl"
    trace = start_trace(path=path, run_id="abc")
    record("llm", agent="Security", input_tokens=10)
    record("tool", agent="Security", tool="read_file")
    end_trace()

    lines = path.read_text().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["run_id"] == "abc" and first["kind"] == "llm" and first["input_tokens"] == 10
    assert len(trace.events) == 2


def test_summary_totals_and_per_agent():
    t = Trace()
    t.record("llm", agent="Security", model="m", input_tokens=100, output_tokens=20, cost_usd=0.001, seconds=1.5)
    t.record("tool", agent="Security", tool="read_file")
    t.record("tool", agent="Security", tool="read_file")
    t.record("llm", agent="Security", model="m", input_tokens=300, output_tokens=40, cost_usd=0.002, seconds=2.0)
    t.record("llm", agent="Aggregator", model="m", input_tokens=50, output_tokens=60, cost_usd=0.0005, seconds=1.0)
    t.record("tool", agent="Quality", tool="grep_code", error="unknown tool")
    t.record("embed", texts=1)

    s = t.summary()
    totals = s["totals"]
    assert totals["llm_calls"] == 3
    assert totals["tool_calls"] == 3
    assert totals["embed_calls"] == 1
    assert totals["errors"] == 1
    assert totals["input_tokens"] == 450
    assert totals["output_tokens"] == 120
    assert totals["cost_usd"] == pytest.approx(0.0035)

    sec = s["agents"]["Security"]
    assert sec["llm_calls"] == 2 and sec["tool_calls"] == 2
    assert sec["tools"] == {"read_file": 2}
    assert sec["llm_seconds"] == pytest.approx(3.5)

    text = format_summary(s)
    assert "3 LLM calls, 3 tool calls" in text
    assert "read_filex2" in text


def test_summary_flags_unpriced_models():
    t = Trace()
    t.record("llm", agent="Security", model="mystery", input_tokens=10, output_tokens=5, cost_usd=None)
    s = t.summary()
    assert s["totals"]["unpriced_models"] == ["mystery"]
    assert "no price for mystery" in format_summary(s)


def test_usage_tokens_counts_thinking_as_output():
    resp = SimpleNamespace(usage_metadata=SimpleNamespace(
        prompt_token_count=1200, candidates_token_count=150, thoughts_token_count=50))
    assert usage_tokens(resp) == (1200, 200)


def test_usage_tokens_handles_missing_fields():
    assert usage_tokens(SimpleNamespace()) == (0, 0)
    resp = SimpleNamespace(usage_metadata=SimpleNamespace(
        prompt_token_count=None, candidates_token_count=7, thoughts_token_count=None))
    assert usage_tokens(resp) == (0, 7)
