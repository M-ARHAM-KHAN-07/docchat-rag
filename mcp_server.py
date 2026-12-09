"""DocChat as an MCP server: lets any MCP client (Claude Desktop, Claude Code, Cursor, ...)
search your documents.

Run (stdio transport, which is how desktop MCP clients launch servers):
    python mcp_server.py

Nothing may be printed to stdout here: in stdio mode stdout *is* the protocol channel.
"""
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from app.generate import answer
from app.retrieve import retrieve
from app.store import get_collection

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

server = MCPServer(
    name="docchat",
    title="DocChat document search",
    instructions=(
        "Search an indexed knowledge base of PDF, TXT and Markdown documents. "
        "Use list_documents to see what is available, search_documents to get relevant passages "
        "with their sources, and cite the source file and page when you answer."
    ),
)


@server.tool(annotations=READ_ONLY)
def list_documents() -> dict:
    """List the documents in the knowledge base and how many chunks each has."""
    counts: dict[str, int] = {}
    for meta in get_collection().get(include=["metadatas"])["metadatas"]:
        counts[meta["source"]] = counts.get(meta["source"], 0) + 1
    return {"documents": [{"name": n, "chunks": c} for n, c in sorted(counts.items())]}


@server.tool(annotations=READ_ONLY)
def search_documents(query: str, top_k: int = 4) -> dict:
    """Semantic search over the documents. Returns the most relevant passages with their
    source file, page and distance (0 = same meaning, 1 = unrelated).
    No LLM is called: you get the raw passages and write the answer yourself.
    An empty result means the documents do not cover the query."""
    top_k = max(1, min(top_k, 10))
    return {"query": query, "passages": retrieve(query, top_k=top_k)}


@server.tool(annotations=READ_ONLY)
def ask_documents(question: str) -> dict:
    """Ask DocChat a question and get its full answer: written from the documents only,
    with [n] citations and the cited passages, or "I don't know" if the documents do not
    cover it. Calls DocChat's own LLM (requires LLM_API_KEY in DocChat's .env)."""
    result = answer(question)
    return {"answer": result["answer"], "sources": result["sources"]}


if __name__ == "__main__":
    server.run("stdio")
