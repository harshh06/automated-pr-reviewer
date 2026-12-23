"""
Check that the model gives a real answer after PARALLEL tool calls, using the
same message conversion the agents use (agents.llm_client.to_gemini_contents).

Makes exactly 2 Gemini calls (~$0.0002). The tool is a local fake, so nothing
else is called.

    cd backend
    ENV_FILE=.env.dev venv/bin/python -m scripts.manual.check_parallel_tools
"""
import sys

import shared.config  # noqa: F401  (loads ENV_FILE)
from agents.llm_client import call_llm, finish_reason, get_raw_model_content, parse_tool_call
from shared.tracing import end_trace, format_summary, start_trace

FAKE_HITS = {
    "alpha": "src/a.py:12: alpha = load()",
    "beta": "src/b.py:40: beta.run()",
    "gamma": "No occurrences found.",
}


def grep_code(pattern: str) -> str:
    """Exact string search across the repository. Returns matching file:line hits."""
    return FAKE_HITS.get(pattern, "No occurrences found.")


def main() -> int:
    trace = start_trace()
    messages = [{
        "role": "user",
        "content": (
            "Call the grep_code tool three times IN PARALLEL, in this single turn, with the "
            "patterns 'alpha', 'beta' and 'gamma'. After you get the results, answer in one "
            "sentence: which patterns were found, and in which files?"
        ),
    }]

    # Call 1: the model should request three tools at once.
    first = call_llm(messages, tools=[grep_code], agent="Check", force_tools=True)
    calls = parse_tool_call(first) or []
    print(f"Call 1: model requested {len(calls)} tool call(s): {[c['args'] for c in calls]}")
    if len(calls) < 2:
        print(f"Model text: {(getattr(first, 'text', None) or '').strip()!r}")
        print("INCONCLUSIVE: the model didn't make parallel calls, so the fix wasn't exercised.")
        end_trace()
        return 2

    # Same history shape the LangGraph agent builds.
    messages.append(get_raw_model_content(first))
    messages.append({"role": "assistant", "tool_calls": calls})
    for c in calls:
        messages.append({"role": "tool", "tool_name": c["name"], "content": grep_code(**c["args"])})

    # Call 2: all results go back as ONE turn; the model must now answer.
    second = call_llm(messages, tools=[grep_code], agent="Check")
    text = (getattr(second, "text", None) or "").strip()
    end_trace()

    print(f"Call 2: finish_reason={finish_reason(second)}, answer={text!r}")
    print(format_summary(trace.summary()))
    if not text:
        print("FAIL: empty answer after parallel tool results.")
        return 1
    print("PASS: the model answered after receiving parallel tool results in one turn.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
