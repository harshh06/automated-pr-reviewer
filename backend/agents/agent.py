from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, List, Dict, Any
import operator
import asyncio
import copy
import time

from agents.llm_client import call_llm, parse_tool_call, format_tool_result, get_raw_model_content
from agents.tools import agent_tools, search_codebase, set_tool_context
from shared.tracing import record
from shared.utils import get_namespace

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    domain: str
    namespace: str
    repo_url: str
    ref: str
    use_rag: bool


def _tools_for(state: AgentState) -> list:
    """All tools, or all except vector search when RAG is turned off."""
    if state.get("use_rag", True):
        return agent_tools
    return [t for t in agent_tools if t is not search_codebase]

def call_llm_node(state: AgentState):
    """The node that actually queries the LLM with the available messaging history and tools."""
    messages = state["messages"]
    domain = state.get("domain", "general")

    # We pass the shared array of tools
    response = call_llm(messages, tools=_tools_for(state), agent=domain)
    raw_content = get_raw_model_content(response)

    tool_calls = parse_tool_call(response)
    if tool_calls:
        # Store the raw Content object so call_llm can replay it with
        # thought_signatures intact on the next turn.
        return {"messages": [
            raw_content,
            {"role": "assistant", "tool_calls": tool_calls}
        ]}
    else:
        # LLM generated final human string answer
        final_text = getattr(response, "text", None)
        if final_text is None and raw_content and raw_content.parts:
            final_text = "".join(getattr(p, "text", "") for p in raw_content.parts)

        return {"messages": [{"role": "assistant", "content": final_text or ""}]}

def call_tool_node(state: AgentState):
    """The node that manually receives requests to run functions and acts as the runtime environment."""
    # Ensure ContextVars are set in this exact thread before tool execution
    if state.get("namespace") and state.get("repo_url"):
        set_tool_context(state.get("namespace"), state.get("repo_url"), state.get("ref"))
        
    last_msg = None
    for msg in reversed(state["messages"]):
        if isinstance(msg, dict) and "tool_calls" in msg:
            last_msg = msg
            break
    if not last_msg:
        return {"messages": []}

    tool_results = []
    for tc in last_msg["tool_calls"]:
        tool_name = tc["name"]
        tool_args = tc.get("args", {})
        
        func_map = {f.__name__: f for f in _tools_for(state)}
        func = func_map.get(tool_name)
        
        error = None
        started = time.monotonic()
        if func:
            try:
                print(f"[{state.get('domain', 'Agent').upper()}] Executing tool '{tool_name}'...")
                result = func(**tool_args)
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
                result = f"Error executing {tool_name}: {str(e)}"
        else:
            error = "unknown tool"
            result = f"Unknown tool: {tool_name}"

        result = str(result)
        record(
            "tool", agent=state.get("domain", "-"), tool=tool_name,
            args={k: str(v)[:200] for k, v in tool_args.items()},
            seconds=round(time.monotonic() - started, 2),
            result_chars=len(result), error=error,
        )
        tool_results.append(format_tool_result(tool_name, result))
            
    return {"messages": tool_results}

def should_continue(state: AgentState):
    """Check the last dict-type message to decide if tools need executing."""
    # Walk backwards to find the last dict message (skip raw Content objects)
    for msg in reversed(state["messages"]):
        if isinstance(msg, dict):
            if "tool_calls" in msg and msg["tool_calls"]:
                return "tool"
            return END
    return END

def create_specialized_agent():
    """Factory function cloning independent isolated LangGraph instances dynamically."""
    graph = StateGraph(AgentState)
    graph.add_node("llm", call_llm_node)
    graph.add_node("tool", call_tool_node)
    graph.add_conditional_edges("llm", should_continue)
    graph.add_edge("tool", "llm")
    graph.set_entry_point("llm")
    return graph.compile()


async def run_agents_in_parallel(repo_url: str, pr_diff: str, ref: str = None, use_rag: bool = True) -> str:
    """Orchestrator Node managing Fan-out and Aggregation behavior."""
    namespace = get_namespace(repo_url)
    
    # Establish the context so Python tools know what repo they are pulling from
    set_tool_context(namespace, repo_url, ref)

    # Fresh executors per review — no shared state across concurrent PRs
    security_agent_executor = create_specialized_agent()
    performance_agent_executor = create_specialized_agent()
    quality_agent_executor = create_specialized_agent()
    
    print(f"\n--- Booting MULTI-AGENT ORCHESTRATOR for {repo_url} (RAG {'on' if use_rag else 'off'}) ---")
    tool_hint = "`search_codebase` or `read_file`" if use_rag else "`read_file` or `grep_code`"
    
    sec_instructions = (
        "You are a strict Security Expert reviewing a Pull Request. Focus SOLELY on: SQL injections, hardcoded keys, unvalidated input, insecure dependencies, auth flaws.\n"
        f"You have access to `{repo_url}` via tools. CRITICAL: You MUST execute {tool_hint} to check for unintended side-effects in surrounding files BEFORE you write your review. Do not provide a final answer until you have called at least one tool.\n"
        f"PR Diff:\n```diff\n{pr_diff}\n```\n\nAnalyze this explicitly for solely Security vulnerabilities."
    )
    perf_instructions = (
        "You are a strict Performance Expert reviewing a Pull Request. Focus SOLELY on: N+1 queries, unindexed searches, inefficient recursive loops, heavy memory allocations.\n"
        f"You have access to `{repo_url}` via tools. CRITICAL: You MUST execute {tool_hint} to check for unintended side-effects in surrounding files BEFORE you write your review. Do not provide a final answer until you have called at least one tool.\n"
        f"PR Diff:\n```diff\n{pr_diff}\n```\n\nAnalyze this explicitly for solely Performance blockages."
    )
    qual_instructions = (
        "You are a strict Code Quality Expert reviewing a Pull Request. Focus SOLELY on: Duplicate logic, terrible naming conventions, missing tests, absent error handling schemas.\n"
        f"You have access to `{repo_url}` via tools. CRITICAL: You MUST execute {tool_hint} to check for unintended side-effects in surrounding files BEFORE you write your review. Do not provide a final answer until you have called at least one tool.\n"
        f"PR Diff:\n```diff\n{pr_diff}\n```\n\nAnalyze this explicitly for solely Code Quality and readability improvements."
    )
    
    print("> Orchestrator: Dispatching sub-agents asynchronously...")
    # Fire all three isolated multi-turn graphs completely parallel asynchronously!
    sec_task = security_agent_executor.ainvoke({"messages": [{"role": "user", "content": sec_instructions}], "domain": "Security", "namespace": namespace, "repo_url": repo_url, "ref": ref, "use_rag": use_rag})
    perf_task = performance_agent_executor.ainvoke({"messages": [{"role": "user", "content": perf_instructions}], "domain": "Performance", "namespace": namespace, "repo_url": repo_url, "ref": ref, "use_rag": use_rag})
    qual_task = quality_agent_executor.ainvoke({"messages": [{"role": "user", "content": qual_instructions}], "domain": "Quality", "namespace": namespace, "repo_url": repo_url, "ref": ref, "use_rag": use_rag})

    # Wait for all tools, searches, and reasoning blocks to complete globally.
    # Hard 5-minute cap: if any agent hangs (Gemini unresponsive), we don't wait forever.
    # The caller (review_task in tasks.py) catches TimeoutError and schedules a retry.
    results = await asyncio.wait_for(
        asyncio.gather(sec_task, perf_task, qual_task),
        timeout=300,
    )
    print("> Orchestrator: All sub-agents successfully completed! Aggregating...")

    def _extract_final_text(result):
        """Walk backwards to find the final text answer (a dict with 'content')."""
        for msg in reversed(result["messages"]):
            if isinstance(msg, dict) and "content" in msg:
                return msg["content"]
        return ""

    sec_findings = _extract_final_text(results[0])
    perf_findings = _extract_final_text(results[1])
    qual_findings = _extract_final_text(results[2])

    # Final Orchestrator Sync (Formatting Node)
    aggregator_instruction = (
        "You are the Lead Master Orchestrator. Aggregate these three isolated unedited expert sub-agent reviews into ONE final structured GitHub Pull Request comment.\n"
        "Be extremely clean. Use markdown natively.\n"
        "Format headers exactly like this:\n## 🤖 Automated PR Review\n\n### 🔒 Security\n### ⚡ Performance\n### 📋 Code Quality\n\n"
        f"Raw Security Findings:\n{sec_findings}\n\n"
        f"Raw Performance Findings:\n{perf_findings}\n\n"
        f"Raw Code Quality Findings:\n{qual_findings}"
    )
    
    # Run the synchronous LLM call in a thread to keep the event loop responsive
    agg_response = await asyncio.to_thread(call_llm, [{"role": "user", "content": aggregator_instruction}], [], "Aggregator")
    
    final_review = getattr(agg_response, "text", None)
    if final_review is None and getattr(agg_response, "candidates", None) and agg_response.candidates:
        parts = agg_response.candidates[0].content.parts
        final_review = "".join(getattr(p, "text", "") for p in parts)
            
    return final_review or "Error: Aggregation failed."
