"""The door for an AI: the Model Context Protocol over HTTP, at /mcp. No package is needed for it."""

import base64
import json

from .actions import ACTIONS, Picture, for_page
from .language import ProgramError
from .workspace import Refused

VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
WELCOME = (
    "Shoal is a researcher's workspace for robot swarms: controllers, tasks, configurations, experiments and mathematical models, kept as files. "
    "The researcher works in the same workspace at the same time and sees every change. Begin with `overview`. Read `reference` on a kind before writing one."
)


def answer(actions, request):
    """The response to one JSON-RPC message, or None for a notification."""
    if not isinstance(request, dict) or request.get("jsonrpc") != "2.0" or not isinstance(request.get("method"), str):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}}
    if "id" not in request:
        return None
    out, method, p = {"jsonrpc": "2.0", "id": request["id"]}, request["method"], request.get("params") or {}
    if method == "initialize":
        v = p.get("protocolVersion")
        return {**out, "result": {"protocolVersion": v if v in VERSIONS else VERSIONS[0], "capabilities": {"tools": {}}, "serverInfo": {"name": "shoal", "version": "1.0"}, "instructions": WELCOME}}
    if method == "ping":
        return {**out, "result": {}}
    if method == "tools/list":
        reads = ("overview", "read", "reference", "history", "difference", "job", "cluster_status", "results", "compare", "compute", "try_out", "score", "evolvable")
        return {**out, "result": {"tools": [{"name": n, "description": a["description"], "inputSchema": a["schema"], "annotations": {"readOnlyHint": n in reads, "destructiveHint": n == "delete", "openWorldHint": False}} for n, a in ACTIONS.items() if a["ai"]]}}
    if method == "tools/call":
        try:
            r = actions.call(p.get("name"), p.get("arguments"), "AI")
        except (Refused, ProgramError, ValueError) as e:
            return {**out, "result": {"isError": True, "content": [{"type": "text", "text": str(e)}]}}
        images = [v for v in r.values() if isinstance(v, Picture)]
        content = [{"type": "text", "text": json.dumps(for_page({k: v for k, v in r.items() if not isinstance(v, Picture)}), ensure_ascii=False, separators=(",", ":"))}]
        content += [{"type": "image", "data": base64.b64encode(i.data).decode(), "mimeType": "image/png"} for i in images if i.form == "png"]
        return {**out, "result": {"content": content}}
    return {**out, "error": {"code": -32601, "message": "Method not found"}}
