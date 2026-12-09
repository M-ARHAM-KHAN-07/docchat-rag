"""End-to-end test of the MCP server, talking to it exactly like an MCP client would.

Run:   python -m tests.test_mcp_server
"""
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).resolve().parent.parent / "mcp_server.py"


def payload(result) -> dict:
    """Tool results carry structured JSON; fall back to the text block."""
    if getattr(result, "structured_content", None):
        return result.structured_content
    return json.loads(result.content[0].text)


async def main() -> int:
    # Launch from an unrelated folder, the way desktop MCP clients do.
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)], cwd=tempfile.gettempdir())
    failures = 0

    def check(name, ok, detail=""):
        nonlocal failures
        failures += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = {t.name: t for t in (await session.list_tools()).tools}
            check("exposes 3 tools", set(tools) == {"list_documents", "search_documents", "ask_documents"}, str(sorted(tools)))
            check("tools marked read-only", all(t.annotations and t.annotations.read_only_hint for t in tools.values()))

            docs = payload(await session.call_tool("list_documents", {}))["documents"]
            check("list_documents", len(docs) >= 3, ", ".join(d["name"] for d in docs))

            hits = payload(await session.call_tool("search_documents", {"query": "How many vacation days do I get?"}))["passages"]
            check("search_documents finds the handbook", bool(hits) and hits[0]["source"] == "employee_handbook.md",
                  f"top: {hits[0]['source']} d={hits[0]['distance']}" if hits else "no hits")

            # Only the bundled samples are checked: users may have uploaded other files.
            samples = {"employee_handbook.md", "product_faq.txt", "security_policy.pdf"}
            off = payload(await session.call_tool("search_documents", {"query": "What is the capital of Australia?"}))["passages"]
            check("search_documents ignores samples for off-topic query", not any(p["source"] in samples for p in off))

            # ask_documents calls the LLM, so it needs an API key (skipped in CI, which has none).
            if os.getenv("LLM_API_KEY") or (Path(__file__).resolve().parent.parent / ".env").exists():
                ans = payload(await session.call_tool("ask_documents", {"question": "What is the minimum password length?"}))
                check("ask_documents answers with a citation", "14" in ans["answer"] and bool(ans["sources"]), ans["answer"][:90])
            else:
                print("[SKIP] ask_documents (no LLM_API_KEY)")

    print("\nAll MCP checks passed." if not failures else f"\n{failures} MCP check(s) failed.")
    return failures


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
