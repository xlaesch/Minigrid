from __future__ import annotations

import json
import sys

from minigrid.mazes.clients import ClientName


def print_audit(client: ClientName, event: dict, *, raw: bool = False) -> None:
    """Display the client event stream beside the maze's own move receipts."""
    if raw:
        print(json.dumps(event, ensure_ascii=False), file=sys.stderr, flush=True)
        return

    kind = event.get("type")
    if kind == "maze.episode_started":
        line = f"Prompt sent to {event['model']}\n{event['prompt']}"
        prefix = "maze"
    elif kind == "maze.move":
        position = event["position"]
        result = (event.get("blocked_by") or "wall") if event["blocked"] else "moved"
        if event["outcome"] == "goal":
            result = "goal reached"
        for happened in event.get("events") or []:
            result += f", {happened}"
        where = "(" + ", ".join(str(c) for c in position) + ")"
        if len(position) == 3:
            where += f"  level {position[2] + 1}"
        line = f"#{event['attempt']:03} {event['direction']:<5} → {where}  ·  {result}"
        prefix = "maze"
    else:
        line = _client_line(client, event)
        prefix = "Codex CLI" if client == "codex" else "Claude Code"
    if line:
        print(f"[{prefix}] {line}", file=sys.stderr, flush=True)


def _client_line(client: ClientName, event: dict) -> str | None:
    kind = event.get("type")
    if client == "codex":
        if kind == "maze.tool_inventory":
            return "Tool inventory (preflight) · " + ", ".join(event["tools"])
        if kind == "thread.started":
            return f"Session {event.get('thread_id')}"
        if kind == "turn.started":
            return "Turn started"
        item = event.get("item", {})
        if kind == "item.started":
            if item.get("type") == "mcp_tool_call":
                args = json.dumps(item.get("arguments"), ensure_ascii=False)
                return f"call {item.get('server')}.{item.get('tool')} {args}"
            if item.get("type") not in {"reasoning", "agent_message"}:
                return f"item started · {item.get('type')}"
        if kind == "item.completed" and item.get("type") == "agent_message":
            return item.get("text") or None
        if (
            kind == "item.completed"
            and item.get("type") == "reasoning"
            and item.get("text")
        ):
            return f"Reasoning summary\n{item['text']}"
        if kind == "turn.completed":
            return "Turn completed"
        if kind == "turn.failed":
            return event.get("error", {}).get("message", "Turn failed")
        return None

    if kind == "system" and event.get("subtype") == "init":
        return "Tool inventory · " + ", ".join(event.get("tools", []))
    if kind == "assistant":
        calls = [
            f"call {item.get('name')} {json.dumps(item.get('input'), ensure_ascii=False)}"
            for item in event.get("message", {}).get("content", [])
            if item.get("type") == "tool_use"
        ]
        return "\n[Claude Code] ".join(calls) if calls else None
    if kind == "result":
        if event.get("result"):
            return event["result"]
        return "Turn failed" if event.get("is_error") else "Turn completed"
    return None
