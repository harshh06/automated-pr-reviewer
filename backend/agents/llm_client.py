from google import genai
from google.genai import types
import os
import time
import shared.config  # noqa: F401  (loads the env file)
from shared.retry_utils import call_with_gemini_retry
from shared.tracing import llm_cost, record

api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None
MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash-lite")

def call_llm(messages, tools, agent: str = "-", tool_mode: str = None):
    """
    Standard interface to call the LLM regardless of provider.

    Messages can be:
      - Plain dicts: {"role": "user"/"assistant"/"tool", "content": ..., ...}
      - Raw Gemini Content objects (preserved from a previous response to keep
        thought_signatures intact).

    tool_mode overrides Gemini's function-calling mode for this turn:
      None   -> AUTO: the model decides whether to call a tool
      "ANY"  -> the model must call a tool (used by checks/tests)
      "NONE" -> the model may not call tools and must answer in text
                (used when an agent has spent its tool budget)

    Returns the raw Gemini response object.
    """
    if not client:
        raise Exception("No Gemini client configured.")

    gemini_contents = to_gemini_contents(messages)

    started = time.monotonic()
    try:
        response = call_with_gemini_retry(
            client.models.generate_content,
            model=MODEL,
            contents=gemini_contents,
            config=types.GenerateContentConfig(
                tools=tools if tools else None,
                # Return tool requests to us instead of letting the SDK run the
                # Python functions itself, so the LangGraph tool node runs (and
                # traces) every tool call.
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                tool_config=types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(mode=tool_mode)
                ) if tool_mode and tools else None,
            ),
        )
    except Exception as e:
        record("llm", agent=agent, model=MODEL, seconds=round(time.monotonic() - started, 2),
               error=f"{type(e).__name__}: {e}"[:300])
        raise

    input_tokens, output_tokens = usage_tokens(response)
    record(
        "llm", agent=agent, model=MODEL, tool_mode=tool_mode,
        seconds=round(time.monotonic() - started, 2),
        input_tokens=input_tokens, output_tokens=output_tokens,
        cost_usd=llm_cost(MODEL, input_tokens, output_tokens),
        tool_requests=[fc.name for fc in (getattr(response, "function_calls", None) or [])],
        finish_reason=finish_reason(response),
    )
    return response


def to_gemini_contents(messages) -> list:
    """
    Convert our message list into Gemini Content objects.

    Messages can be:
      - Plain dicts: {"role": "user"/"assistant"/"tool", "content": ..., ...}
      - Raw Gemini Content objects (preserved from a previous response to keep
        thought_signatures intact).

    Consecutive tool results are sent back as ONE turn with one function_response
    part per call. When the model requests several tools at once (parallel
    function calling), Gemini expects all their results together in the next
    turn, not as separate turns.
    """
    contents = []
    tool_turn = None  # the Content currently collecting consecutive tool results
    for msg in messages:
        # A native Gemini Content object passes through as-is. This preserves
        # thought_signatures on model function-call parts, which Gemini 3
        # models require for multi-turn tool use.
        if isinstance(msg, types.Content):
            contents.append(msg)
            tool_turn = None
            continue

        role = msg.get("role")

        # Skip LangGraph routing markers: the raw Content object (above)
        # already contains the function_call parts with thought_signatures.
        if role == "assistant" and "tool_calls" in msg:
            continue

        if role == "tool":
            part = types.Part.from_function_response(
                name=msg["tool_name"], response={"result": msg["content"]}
            )
            if tool_turn is None:
                tool_turn = types.Content(role="user", parts=[part])
                contents.append(tool_turn)
            else:
                tool_turn.parts.append(part)
            continue

        tool_turn = None
        if role == "user":
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=msg["content"])]))
        elif role == "assistant":
            contents.append(types.Content(role="model", parts=[types.Part.from_text(text=msg.get("content", ""))]))
    return contents


def finish_reason(response):
    """Why the model stopped (e.g. STOP, MAX_TOKENS, SAFETY), or None if absent."""
    candidates = getattr(response, "candidates", None)
    if not candidates:
        return None
    reason = getattr(candidates[0], "finish_reason", None)
    return getattr(reason, "name", None) or (str(reason) if reason is not None else None)


def usage_tokens(response) -> tuple:
    """(input, output) tokens from a Gemini response. Output includes thinking tokens."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return 0, 0
    output = (usage.candidates_token_count or 0) + (getattr(usage, "thoughts_token_count", None) or 0)
    return usage.prompt_token_count or 0, output

def parse_tool_call(response):
    """Extracts requested tool calls from the provider's response format."""
    if response and getattr(response, "function_calls", None):
        calls = []
        for fc in response.function_calls:
            calls.append({
                "id": fc.name,
                "name": fc.name,
                "args": dict(fc.args) if fc.args else {}
            })
        return calls
    return None


def get_raw_model_content(response):
    """
    Return the raw Content object from the model's response.

    This Content object contains the function_call parts WITH their
    thought_signatures, which must be echoed back on the next turn for
    Gemini 3+ models.
    """
    if response and getattr(response, "candidates", None) and response.candidates:
        return response.candidates[0].content
    return None


def format_tool_result(tool_name, result_str):
    """Formats the executed tool return value into our generic message format."""
    return {
        "role": "tool",
        "tool_name": tool_name,
        "content": str(result_str)
    }
