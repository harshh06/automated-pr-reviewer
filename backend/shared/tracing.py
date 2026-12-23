"""
tracing.py
Small, file-based tracing for reviews: one JSON line per LLM call, tool call
and embedding call, plus a summary (cost, time, counts per agent).

Usage:
    trace = start_trace(path=Path("runs/x.trace.jsonl"))
    ... run the review; instrumented code calls record(...) ...
    end_trace()
    print(format_summary(trace.summary()))

When no trace is active, record() does nothing, so production code paths
(Celery tasks) are unaffected until they opt in.

One trace is active per process at a time. That fits the CLI and Celery's
prefork workers (one task per process). The three agents run in threads
inside one review, so writes are guarded by a lock.
"""
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# USD per 1M tokens: (input, output). Approximate list prices; update from the
# provider's pricing page when they change. Unknown models are costed at 0 and
# flagged in the summary.
PRICES_PER_MTOK = {
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
}


def llm_cost(model: str, input_tokens: int, output_tokens: int) -> Optional[float]:
    """Dollar cost of one call, or None if the model has no price entry."""
    prices = PRICES_PER_MTOK.get(model)
    if prices is None:
        return None
    price_in, price_out = prices
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


class Trace:
    def __init__(self, path: Optional[Path] = None, run_id: Optional[str] = None):
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.path = path
        self.events: list = []
        self._lock = threading.Lock()
        self._started = time.monotonic()
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, kind: str, **fields) -> None:
        event = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "run_id": self.run_id,
            "kind": kind,
            **fields,
        }
        line = json.dumps(event, default=str)
        with self._lock:
            self.events.append(event)
            if self.path:
                with self.path.open("a") as f:
                    f.write(line + "\n")

    def summary(self) -> dict:
        """Totals plus a per-agent breakdown, computed from the recorded events."""
        agents: dict = {}
        totals = {"llm_calls": 0, "tool_calls": 0, "embed_calls": 0, "errors": 0, "empty_responses": 0,
                  "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
        unpriced = set()
        budget_hit = set()
        for e in self.events:
            a = agents.setdefault(e.get("agent", "-"), {
                "llm_calls": 0, "tool_calls": 0, "input_tokens": 0,
                "output_tokens": 0, "cost_usd": 0.0, "llm_seconds": 0.0, "tools": {},
            })
            if e.get("error"):
                totals["errors"] += 1
            if e["kind"] == "llm":
                a["llm_calls"] += 1
                a["input_tokens"] += e.get("input_tokens", 0)
                a["output_tokens"] += e.get("output_tokens", 0)
                a["llm_seconds"] += e.get("seconds", 0.0)
                if e.get("cost_usd") is None:
                    unpriced.add(e.get("model"))
                else:
                    a["cost_usd"] += e["cost_usd"]
                totals["llm_calls"] += 1
                # No text and no tool request: the model returned nothing usable.
                if not e.get("error") and e.get("output_tokens", 0) == 0 and not e.get("tool_requests"):
                    totals["empty_responses"] += 1
            elif e["kind"] == "tool":
                a["tool_calls"] += 1
                a["tools"][e["tool"]] = a["tools"].get(e["tool"], 0) + 1
                totals["tool_calls"] += 1
            elif e["kind"] == "embed":
                totals["embed_calls"] += 1
            elif e["kind"] == "tool_budget_reached":
                budget_hit.add(e.get("agent"))
        for a in agents.values():
            for key in ("input_tokens", "output_tokens", "cost_usd"):
                totals[key] += a[key]
        totals["seconds"] = round(time.monotonic() - self._started, 1)
        totals["unpriced_models"] = sorted(m for m in unpriced if m)
        totals["tool_budget_reached"] = sorted(a for a in budget_hit if a)
        return {"run_id": self.run_id, "totals": totals, "agents": agents}


_current: Optional[Trace] = None


def start_trace(path: Optional[Path] = None, run_id: Optional[str] = None) -> Trace:
    global _current
    _current = Trace(path=path, run_id=run_id)
    return _current


def end_trace() -> Optional[Trace]:
    global _current
    trace, _current = _current, None
    return trace


def record(kind: str, **fields) -> None:
    """Record an event on the active trace; a no-op when none is active."""
    if _current is not None:
        _current.record(kind, **fields)


def format_summary(summary: dict) -> str:
    t = summary["totals"]
    lines = [
        f"Trace {summary['run_id']}: {t['llm_calls']} LLM calls, {t['tool_calls']} tool calls, "
        f"{t['embed_calls']} embedding calls, {t['errors']} errors",
        f"  tokens {t['input_tokens']:,} in / {t['output_tokens']:,} out, "
        f"cost ${t['cost_usd']:.4f}, {t['seconds']}s",
    ]
    for name, a in summary["agents"].items():
        if name == "-":
            continue
        tools = ", ".join(f"{k}x{v}" for k, v in sorted(a["tools"].items())) or "none"
        lines.append(
            f"  {name:<12} {a['llm_calls']} LLM ({a['llm_seconds']:.1f}s), "
            f"{a['tool_calls']} tools [{tools}], ${a['cost_usd']:.4f}"
        )
    if t["empty_responses"]:
        lines.append(
            f"  WARNING: {t['empty_responses']} empty LLM response(s); "
            "check finish_reason in the trace file"
        )
    if t["tool_budget_reached"]:
        lines.append(f"  NOTE: tool budget reached by {', '.join(t['tool_budget_reached'])}")
    if t["unpriced_models"]:
        lines.append(f"  (no price for {', '.join(t['unpriced_models'])}: cost shown as $0)")
    return "\n".join(lines)
