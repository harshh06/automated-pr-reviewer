from types import SimpleNamespace

from google.genai import types

from agents.llm_client import finish_reason, to_gemini_contents
from shared.tracing import Trace, format_summary


def tool_msg(name, content):
    return {"role": "tool", "tool_name": name, "content": content}


def model_turn_with_calls(*names):
    """What Gemini returns when it asks for several tools at once."""
    return types.Content(role="model", parts=[
        types.Part.from_function_call(name=n, args={}) for n in names
    ])


def test_parallel_tool_results_are_sent_as_one_turn():
    messages = [
        {"role": "user", "content": "review this"},
        model_turn_with_calls("grep_code", "grep_code", "grep_code"),
        {"role": "assistant", "tool_calls": [{"name": "grep_code"}] * 3},  # routing marker
        tool_msg("grep_code", "a"),
        tool_msg("grep_code", "b"),
        tool_msg("grep_code", "c"),
    ]
    contents = to_gemini_contents(messages)

    assert [c.role for c in contents] == ["user", "model", "user"]
    results = contents[2].parts
    assert len(results) == 3
    assert [p.function_response.response["result"] for p in results] == ["a", "b", "c"]


def test_separate_tool_rounds_stay_separate_turns():
    messages = [
        {"role": "user", "content": "review this"},
        model_turn_with_calls("read_file"),
        tool_msg("read_file", "file 1"),
        model_turn_with_calls("grep_code"),
        tool_msg("grep_code", "hits"),
    ]
    contents = to_gemini_contents(messages)

    assert [c.role for c in contents] == ["user", "model", "user", "model", "user"]
    assert len(contents[2].parts) == 1 and len(contents[4].parts) == 1


def test_text_messages_convert_to_user_and_model_roles():
    contents = to_gemini_contents([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ])
    assert [c.role for c in contents] == ["user", "model"]
    assert contents[1].parts[0].text == "hello"


def test_finish_reason_reads_enum_name():
    resp = SimpleNamespace(candidates=[SimpleNamespace(finish_reason=types.FinishReason.MAX_TOKENS)])
    assert finish_reason(resp) == "MAX_TOKENS"


def test_finish_reason_missing():
    assert finish_reason(SimpleNamespace()) is None
    assert finish_reason(SimpleNamespace(candidates=[])) is None


def test_empty_llm_response_is_flagged_in_summary():
    t = Trace()
    t.record("llm", agent="Security", model="m", input_tokens=809, output_tokens=0,
             cost_usd=0.0, tool_requests=[], finish_reason="STOP")
    t.record("llm", agent="Quality", model="m", input_tokens=100, output_tokens=0,
             cost_usd=0.0, tool_requests=["read_file"])  # a tool request isn't empty
    s = t.summary()
    assert s["totals"]["empty_responses"] == 1
    assert "1 empty LLM response" in format_summary(s)
