# myHealthInsure GraphRAG Engine (Python / FastAPI)

Python port of the Java/Spring engine in `../HealthInsuranceGraphRagEngine_SpringAI`, which is left
unchanged. It answers members' health-insurance coverage questions from a Neo4j coverage ontology,
falling back to a Chroma vector index of the benefit summary PDF.

| Concern | Java port | This project |
|---|---|---|
| HTTP API | Spring Boot 4.2 REST | FastAPI + uvicorn |
| Agent flow | LangGraph4j 1.9 | LangGraph (`StateGraph`, `interrupt()`, `PostgresSaver`) |
| LLM + embeddings | Spring AI 2.1 (OpenAI) | LangChain (`langchain-openai`) |
| Handbook index | Chroma server via Spring AI | Chroma server via its v2 REST API (httpx) |
| Coverage graph | Neo4j Java driver 6 | neo4j Python driver |
| Auth | Spring Security OAuth2 resource server | PyJWT + JWKS (RS256) |
| Tracing | Micrometer + OpenTelemetry | OpenTelemetry SDK |

Requires Python 3.12+.

```bash
python3 -m venv .venv && .venv/bin/pip install -e . --group dev
```

## Flow

```
extract → execute_neo4j ─┬─ graph_path    → synthesize_graph ─┬─ answered ───────────────────────────────────→ END
                         │                                      └─ not_applicable ─┐
                         └─ fallback_path ─────────────────────────────────────────┴→ vector_fallback → synthesize_vector → END
```

The complete flow, with the steps that pause for the member (drawn by hand: update it when the flow
changes; `draw-graph` writes the bare topology from the code):

![LangGraph flow with human in the loop](docs/langgraph-flow.svg)

`execute_neo4j` searches the graph with one fixed, parameterized query (`COVERAGE_QUERY` in
`adapter/neo4j/ontology.py`): a coverage path matches when its condition or procedure name
contains any extracted term, or a term contains one of the node's `aliases` as whole words
(e.g. "left knee MRI" → `knee mri` → "Knee MRI Scan"). The LLM never writes Cypher.
Aliases are seeded with the graph, so re-run `seed-graph` after changing them.

The graph holds these MRIs:

| Procedure | CPT | Body sites | Indicated by (ICD-10) |
|---|---|---|---|
| Knee MRI Scan | 73721 | knee | Lateral Meniscus Tear (M23.26), Medial Meniscus Tear (M23.23) |
| Shoulder MRI Scan | 73221 | shoulder | Rotator Cuff Tear (M75.100) |
| Lumbar Spine MRI Scan | 72148 | lumbar, lower back | Lumbar Disc Herniation (M51.26) |
| Brain MRI Scan | 70551 | brain, head | Epilepsy (G40.909) |
| Hip MRI Scan | 73721 (any lower-extremity joint, as the knee) | hip | Hip Avascular Necrosis (M87.059) |
| Cervical Spine MRI Scan | 72141 | cervical spine, neck | Cervical Disc Herniation (M50.20) |

"MRI" alone names all of them (`generic_aliases`). The question's body site (`body_sites`), or else its
condition (`INDICATIONS`), picks the one meant: "an MRI for a rotator cuff tear" is the shoulder MRI.
"A herniated disc" names both disc conditions until a body site, or the MRI asked about, says which.
To add an MRI, add its node, an indication, and its id to `MRI_PROCEDURE_IDS`, take its site out of
`OTHER_BODY_SITES`, then re-run `seed-graph` and `ingest-handbook`.

`OTHER_BODY_SITES` lists sites no seeded procedure concerns. A question naming a procedure at one of
those, and no condition the graph knows ("Is an ankle MRI covered?"), is answered from the
handbook without a model call or graph search, instead of being read as one of the seeded MRIs.

Coverage is organised by health plan and plan year:

```
(:HealthPlan {planId, planName, planType})
  -[:HAS_VERSION {planYear}]-> (:PlanVersion {validFrom, validTo})
  -[:HAS_RULE]-> (:CoverageRule {service, copay | coinsurance, priorAuth})
  -[:APPLIES_TO]-> (:FHIR_Procedure) <-[:INDICATES_PROCEDURE]- (:FHIR_Condition)
```

A lookup only searches the member's plan (the token's `plan_id`, ignoring case) and the plan
version in effect today (`validFrom <= $as_of <= validTo`, Neo4j dates). Each plan's rules are kept
by plan year in `ontology.py` (`PLANS`); a uniqueness constraint keeps one `HealthPlan` per
`planId`. For a new plan year, add its rules and re-run `seed-graph`; earlier years are never
changed. Until then the plan has no version that year, lookups fall back to the handbook, and
`seed-graph` logs a warning.

Only a non-empty graph result is answered from the graph. No clinical terms, zero records, a
Neo4j failure (unreachable, timeout, rejected query), or records that don't apply to what was
asked (the graph-answer step replies `NO_APPLICABLE_RULE`, e.g. a knee-MRI rule for an ankle-MRI
question) all fall back to the handbook.

## REST API

| Method | Path | Auth | Notes |
|---|---|---|---|
| `POST` | `/api/v1/chat` | `Authorization: Bearer <RS256 JWT with member_id, plan_id>` | Body `{"user_query": "..."}` |
| `GET` | `/health` | none | Liveness |

```json
{"member_id": "M-1001", "plan_id": "PPO-GOLD", "user_query": "...",
 "extracted_entities": ["meniscus tear", "Imaging"], "executed_cypher": "MATCH ...",
 "routing_path_taken": "Graph Ontology Path (Neo4j)", "final_response": "..."}
```

- Empty or missing `user_query`: `200 {"final_response": "⚠️ Error: The request payload was empty."}`
- Missing or invalid token: `401 {"detail": "Missing bearer token." | "Invalid bearer token."}`
- Unknown field or malformed JSON: `422 {"detail": ...}`
- Unexpected failure: `500 {"detail": "Internal Cognitive Engine Crash: <Type> - <message>"}`

## Run

```bash
cp .env.example .env                    # set OPENAI_API_KEY and JWT_JWKS_URL
docker compose up -d --build            # Neo4j :7474/:7687, Chroma :8001, API :8000, UI :3000
docker compose run --rm api seed-graph       # wipe Neo4j, seed the FHIR/HL7 ontology
docker compose run --rm api ingest-handbook  # rebuild the handbook index (OpenAI calls)
```

On the host instead: `.venv/bin/myhealthinsure`, with `NEO4J_URI=bolt://localhost:7687` and
`CHROMA_URL=http://localhost:8001` in the environment.

| Command (`myhealthinsure <command>`) | What it does |
|---|---|
| *(none)* or `serve` | REST API on `:8000` |
| `seed-graph` | `DETACH DELETE` everything, then seed the ontology |
| `ingest-handbook` | Rebuild the Chroma collection from `HANDBOOK_PDF_PATH`, tagging chunks with the graph's metadata |
| `draw-graph [--png] [--output FILE]` | Write the flow as Mermaid (PNG via mermaid.ink) |

The default Chroma tenant/database/collection (`default_tenant`/`default_database`/`langchain`)
match what the original Python engine writes.

Each handbook chunk carries the coverage graph's metadata, read from `ontology.py`: `plan_id`
(the seeded plan the PDF describes, `HANDBOOK_PLAN_ID`, default `PPO-Gold`) and, for the
conditions and procedures the chunk names (by display name or alias), `condition_ids`,
`icd10_codes`, `procedure_ids` and `cpt_codes`. Retrieval returns only chunks of the member's own
plan. An index built before this tagging (including one written by the original Python engine) has no plan
on its chunks, so it returns nothing: re-run `ingest-handbook`.

The PDF's own plan name ("Connect Silver 3250/4900 Indiv Medical/Rx Deductible", `SOURCE_PLAN_NAME`
in `adapter/vectorstore/indexer.py`) is replaced by that plan's name (`ontology.PLAN_NAMES`, PPO-Gold: "PPO Gold") before chunking, and
chunks carry it as `plan_name` metadata. The graph's plan node holds the same name (`planName`), which
`COVERAGE_QUERY` returns as `plan_name`, so handbook and graph answers both say "PPO Gold". The plan
id `PPO-Gold` stays what members' tokens carry and lookups match. Its "Plan Type: EPO" (`SOURCE_PLAN_TYPE`) likewise becomes that
plan's type from `ontology.PLAN_TYPES` (PPO-Gold: `PPO`), which the graph's plan node also holds
(`planType`, returned by `COVERAGE_QUERY` as `plan_type`) and every chunk carries as `plan_type` metadata. The default plan id is `ontology.PPO_GOLD`,
which the graph's `PLANS` also uses. The insurer's name "Cigna" (`SOURCE_INSURER_NAME`)
becomes "Boston" (`ontology.INSURER_NAME`) throughout, so "Cigna Health and Life Insurance Co." reads
"Boston Health and Life Insurance Co."; its web and email addresses are left as they are.
The handbook prompt also states the insurer's name, so the model doesn't guess it from those addresses.

## Configuration

All settings live in `src/myhealthinsure/config.py` (pydantic-settings, read from the environment
and `.env`) and use the same environment variable names as the Java port (`NEO4J_URI`, `OPENAI_API_KEY`, `JWT_JWKS_URL`, ...). Every outbound
call has a timeout: Neo4j connect 3 s / query 5 s, OpenAI 60 s, Chroma 10 s, JWKS 5 s.

Model reasoning: term extraction, which runs only for questions naming nothing in the ontology, uses
`LLM_EXTRACT_REASONING_EFFORT=minimal` (about half the time of `low`, with the same terms); answers use
`LLM_ANSWER_REASONING_EFFORT=minimal` (about half the time of `low`, with the same eval results) and
`LLM_ANSWER_VERBOSITY=low`.

## Member health record (FHIR)

When a question names a procedure but no condition ("Do I need prior authorization for an MRI?"),
the `member_record` step reads the member's active conditions from a FHIR R4 server and maps their
ICD-10 codes to the graph's conditions (M23.26 → Lateral Meniscus Tear), keeping those that indicate
the procedure (epilepsy is never proposed for a knee MRI). The flow then **pauses
for the member**: the `confirm_condition` and `ask_condition` nodes call LangGraph's `interrupt()`, the
state is kept per conversation in a checkpointer, and the member's reply resumes the node with
`Command(resume=reply)`:

- **A condition matches** → paused in `confirm_condition`: *"Your health record shows Lateral
  Meniscus Tear. Is your question about the Knee MRI Scan for this condition?"* The record's
  condition is used only after the member approves ("yes"); naming another condition uses that one;
  "no" asks which condition instead.
- **None matches** (or the member has no record) → paused in `ask_condition`: *"Which condition
  is the Knee MRI Scan for?"* Naming one searches with it; "I don't know" searches without.
- **The server is unreachable or slow** (`FHIR_TIMEOUT`, default 5s): no pause; the search goes
  ahead with the question's own terms.
- **No FHIR server is configured** (`FHIR_BASE_URL` unset) → paused in `ask_condition`, as when
  the record names no condition. The app asks rather than guessing: "an MRI" alone could be
  any of the MRIs, and the condition says which.

A pause is returned with HTTP 200 as `{"final_response", "conversation_id", "awaiting"}` (on
`/chat/stream`, a `prompt` event). The member's next message, sent with that `conversation_id`,
resumes the flow where it stopped. A paused flow belongs to the member who started it and waits 15
minutes; a message that is a new question (it names a procedure or a plan year) starts over instead.

Paused flows are kept in **Postgres** (`postgres` service in docker-compose), so they survive API
restarts and are shared by every API instance:

| Table | Holds |
|---|---|
| `checkpoints`, `checkpoint_blobs`, `checkpoint_writes` | LangGraph's checkpoints (`PostgresSaver`): the flow's state, by conversation id |
| `paused_conversation` | who each paused flow waits for, what they were asked, and until when |

Finished flows' checkpoints are deleted within a minute (they hold the approved condition). Without
`CONVERSATIONS_DATABASE_URL` they are kept in memory and a restart loses them. `POSTGRES_TIMEOUT`
(default 5s) bounds connecting and each statement. The real-database test runs with
`TEST_POSTGRES_URL=postgresql://localhost:5432/myhealthinsure .venv/bin/pytest`.

A member is the `Patient` whose identifier is `urn:myhealthinsure:member|<member_id>`. Only ICD-10
codes are read, and they are never logged (only counts). The record is off unless `FHIR_BASE_URL`
is set. For development, use the public HAPI test server, which holds **synthetic data only**: it
is world-readable and wiped from time to time.

```bash
scripts/fhir-seed-test-patient.sh        # test member M-1001 with an active M23.26 condition; safe to re-run
FHIR_BASE_URL=https://hapi.fhir.org/baseR4 docker compose up -d --build api
```

## Tracing and answer audit

Every request is one OpenTelemetry trace: the HTTP request, each flow step (`flow extract`,
`flow member_record`, `flow execute_neo4j`, ...), and under them the FHIR calls, embeddings and
OpenAI calls. Docker Compose runs Jaeger: open http://localhost:16686 and pick the
`myhealthinsure-graphrag-engine` service. Prompt and answer text are not put on spans.

- Each response has an `X-Trace-Id` header (readable from the UI through CORS); log lines show the
  same id in `[...]` after the level.
- Every answer is kept in the `answer_audit` table, in the conversation database: question,
  routing path, plan years, terms, the graph records or handbook passages the answer was written
  from, whether the health record was read and which condition the member approved, the model,
  the prompt version (`VERSION` in `adapter/llm/prompts.py`) and the trace id. Pauses and rejected plan years
  are not answers and aren't kept. The table holds protected health information.

```bash
docker compose exec postgres psql -U myhealthinsure -d myhealthinsure \
  -c "SELECT answered_at, member_id, routing_path, condition_source, trace_id FROM answer_audit ORDER BY answered_at DESC LIMIT 10"
```

| Setting | Default |
| --- | --- |
| `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` | unset: spans are recorded but not sent (Compose: `http://jaeger:4318/v1/traces`) |
| `TRACING_SAMPLING_PROBABILITY` | `1.0` (every request); lower it under real traffic |

## LLM observability (Langfuse)

Docker Compose runs Langfuse at http://localhost:3001: log in as `admin@myhealthinsure.local` /
`langfuse-local-admin` and open the **Coverage engine** project. The API sends every trace there
as well as to Jaeger:

- Each flow run is a `coverage inquiry` agent observation; each OpenAI call is a generation with
  its model, tokens and cost.
- A run's session is its conversation id, so a question that paused for the member and the reply
  that resumed it are grouped under **Sessions**.
- With `LANGFUSE_CAPTURE_CONTENT=true` (Compose's default, for local testing with synthetic
  members), runs also carry the member id, the member's message and the reply, and generations
  carry their prompt and answer. That is health information: only Langfuse (and LangSmith, under its own
  capture setting) receives it, and it is removed from what goes to Jaeger. The setting is off by default outside Compose.

| Setting | Default |
| --- | --- |
| `LANGFUSE_OTLP_ENDPOINT` | unset: off (Compose: `http://langfuse-web:3000/api/public/otel/v1/traces`) |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | the project's keys (Compose creates `pk-lf-myhealthinsure-local` / `sk-lf-myhealthinsure-local`) |
| `LANGFUSE_CAPTURE_CONTENT` | `false` (Compose: `true`) |
| `LANGFUSE_TIMEOUT` | `5s` per export |

The keys, passwords and secrets in Compose are local development defaults; override them (for
example in `.env`) anywhere else.

## LLM observability (LangSmith)

The API can also send every trace to LangSmith, over its OpenTelemetry endpoint. It uses the
same spans as Langfuse, renamed to LangSmith's attributes:

- Each flow run is a `coverage inquiry` chain run, and each OpenAI call is an LLM run with its
  model and tokens. Steps, Neo4j, FHIR and Chroma calls nest under the run.
- Each run, and every span under it, has the conversation id as `thread_id` metadata, so a
  question that paused for the member and the reply that resumed it form one **Thread**, with its
  token totals.
- With `LANGSMITH_CAPTURE_CONTENT=true`, runs also carry the member id, the member's message and
  the reply, and LLM runs carry their prompt and answer. That is health information sent to a
  hosted service: turn it on only with synthetic members, or under an agreement that covers it. It
  is off by default, also in Compose, and set apart from Langfuse's.
- Leave `LANGSMITH_TRACING` / `LANGCHAIN_TRACING_V2` unset. LangChain's own tracing would send every
  prompt and reply whatever these settings say, so the API logs a warning when it is on.

| Setting | Default |
| --- | --- |
| `LANGSMITH_OTLP_ENDPOINT` | unset: off. US: `https://api.smith.langchain.com/otel/v1/traces`; EU: `https://eu.api.smith.langchain.com/otel/v1/traces`; self-hosted: `https://<host>/api/v1/otel/v1/traces` |
| `LANGSMITH_API_KEY` | the workspace's API key |
| `LANGSMITH_PROJECT` | unset: the workspace's default project |
| `LANGSMITH_CAPTURE_CONTENT` | `false` |
| `LANGSMITH_TIMEOUT` | `5s` per export |

## Layout (dependencies point inward)

```
src/myhealthinsure/
├── domain/      models, DomainError subclasses, ports (ABCs). No framework imports.
├── service/     CoverageInquiryService + agent/coverage_graph (LangGraph). Depends on ports only.
├── adapter/     neo4j/, vectorstore/ (Chroma), llm/ (LangChain), auth/ (JWT), fhir/, postgres/, observability/
├── entrypoint/  rest/ (FastAPI app, DTOs, error mapping), security.py, wiring.py (composition root), cli.py
└── config.py    Settings (pydantic-settings)
```

## Test

```bash
.venv/bin/pytest
.venv/bin/ruff check src tests
```

Unit tests cover the domain and the flow with in-memory port fakes. Adapter tests cover Neo4j
against mocked drivers, LangChain against a fake chat model, FHIR and Chroma against
`httpx.MockTransport`, the SQL tables on SQLite, and JWT verification with real RS256 tokens served
from a local JWKS endpoint. API tests run the app, security included, through FastAPI's
`TestClient`. `evals/run_evals.py` grades real-model answers against a running API.

### Evals in LangSmith

`run_evals.py --langsmith` runs the same evals as a LangSmith experiment, so runs can be compared
side by side in LangSmith:

```bash
export LANGSMITH_API_KEY=lsv2_...          # outside the US region, also LANGSMITH_ENDPOINT
EVAL_TOKEN=<member JWT> .venv/bin/python evals/run_evals.py --langsmith --runs 3
```

- `evals/dataset.json` is kept as the LangSmith dataset `myhealthinsure-coverage-evals` (or
  `--langsmith-dataset` / `LANGSMITH_EVAL_DATASET`). Each case is one example, matched by its id:
  new cases are added, edited ones updated, removed ones left there.
- Each answer is scored `passed`, `route`, `facts` and `no_forbidden` (0 or 1), with what was
  missing or forbidden as the comment. `--runs` becomes LangSmith's repetitions, `--workers` its
  concurrency, and `--only` limits the experiment to those examples.
- The local report in `evals/results/` is still written, and names the experiment.
- The experiment stores the questions and the API's answers. They are for the synthetic eval member,
  so keep `EVAL_TOKEN` a test member's token.
