# Architecture & Engineering Standards (Python port)

## Tech stack
- Python 3.12+, FastAPI + uvicorn, LangGraph, LangChain (`langchain-openai`), neo4j Python driver, httpx, PyJWT, pydantic 2 / pydantic-settings, OpenTelemetry SDK.
- A virtualenv in `.venv` (`python3 -m venv .venv && .venv/bin/pip install -e . --group dev`); never the system Python.

## Verification (run after every change)
- `.venv/bin/pytest`, which must pass with no failures.
- `.venv/bin/ruff check src tests`, which must pass.
- `.venv/bin/myhealthinsure draw-graph --output /tmp/flow.mmd`: the CLI starts without OpenAI/Neo4j.

## Layering: `entrypoint -> service -> domain <- adapter`
1. `domain/` imports no FastAPI, Neo4j, LangChain, LangGraph or httpx. Ports are ABCs in `domain/ports.py`.
2. `service/` depends only on domain ports (plus LangGraph for the flow and `logging`). Everything is wired in `entrypoint/wiring.py`.
3. Validate external input at the boundary: request DTOs in `entrypoint/rest/dto.py`, LLM structured output in `adapter/llm`, JWT claims in `adapter/auth`. Pass domain objects inward, never raw dicts or JSON.
4. Raise `DomainError` subclasses in domain/service; choose HTTP status codes only in `entrypoint/rest/errors.py` and `entrypoint/security.py`.
5. Every outbound call (Neo4j, OpenAI, Chroma, FHIR, JWKS, Postgres, Langfuse, mermaid.ink) has an explicit timeout. Log with `logging` and key-values (`log.info("...", extra=kv(...))`), never `print`.
6. CLI commands import only the clients they use, so `seed-graph` and `draw-graph` start without OpenAI.

## Invariants
- The coverage query (`COVERAGE_QUERY`) and the seed statements both come from `adapter/neo4j/ontology.py`. Change the ontology only there.
- `RoutingPath` labels and the JSON field names in `entrypoint/rest/dto.py` are the UI's contract.
- The graph is searched with that fixed query, never LLM-written Cypher; terms reach it only as the `$terms` parameter. It runs only in `execute_read` on a `READ_ACCESS` session, with a transaction timeout and zero retries.
- Prompts go to the model as messages, never as templates, so braces in records can't break rendering.
- Flow state holds only JSON-serializable values, so `PostgresSaver` can store it.

## Testing
- Unit (`domain`, `service`): in-memory fakes in `tests/support`. No network.
- Adapters and API: mocked drivers, `FakeChatModel`, `httpx.MockTransport`, SQLite, a local JWKS server, FastAPI's `TestClient`.
- Every bug fix gets a regression test that fails before the fix.
