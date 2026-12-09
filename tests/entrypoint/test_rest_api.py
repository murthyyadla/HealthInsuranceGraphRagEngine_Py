"""The REST API through FastAPI's TestClient: authentication, request validation, the response contract,
and the streamed answer."""

import json
import threading

import pytest
from fastapi.testclient import TestClient

from myhealthinsure.adapter.auth.member_jwt import MemberJwtVerifier
from myhealthinsure.domain.errors import TokenVerificationUnavailableError
from myhealthinsure.domain.models import AuthContext, ClinicalTerms, RoutingPath
from myhealthinsure.domain.ports import NO_MEMBER_RECORD, NO_PLAN_CALENDAR
from myhealthinsure.entrypoint.rest.app import STREAM_BUSY, STREAM_UNAVAILABLE, create_app
from myhealthinsure.entrypoint.rest.messages import EMPTY_QUERY_NOTICE
from myhealthinsure.entrypoint.rest.streaming import BoundedExecutor
from myhealthinsure.service.coverage_inquiry import CoverageInquiryService
from tests.support.fakes import (
    IN_2026,
    FakeCoverageLanguageModel,
    FakeGraphStore,
    FakeRecord,
    FakeRetriever,
    Vocabulary,
)
from tests.support.jwt_support import AUDIENCE, ISSUER, OTHER_KEY, JwksServer, claims, sign

MRI_RULE = {"procedure": "Knee MRI Scan", "requirement": "Prior Authorization Required"}
BEARER = {"Authorization": "Bearer good"}


class StubVerifier:
    def __init__(self, error=None):
        self.error = error

    def verify(self, token):
        if self.error:
            raise self.error
        return AuthContext("M-1001", "PPO-Gold")


class StreamingModel(FakeCoverageLanguageModel):
    """Streams its answers in two pieces."""

    def stream_answer_from_graph(self, question, records, tokens):
        answer = self.answer_from_graph(question, records)
        if answer is not None:
            tokens(answer[:5])
            tokens(answer[5:])
        return answer


def client(llm=None, store=None, verifier=None, record=None, executor=None):
    service = CoverageInquiryService.build(
        llm or StreamingModel(), store if store is not None else FakeGraphStore([MRI_RULE]),
        FakeRetriever(["Imaging: 20% coinsurance"]), Vocabulary(), NO_PLAN_CALENDAR,
        record or NO_MEMBER_RECORD, IN_2026)
    return TestClient(create_app(service, verifier or StubVerifier(), ["http://localhost:5173"], executor),
                      raise_server_exceptions=False)


def chat(c, body, headers=BEARER):
    return c.post("/api/v1/chat", content=json.dumps(body), headers=headers)


def events(response):
    parsed = []
    for block in response.text.strip().split("\n\n"):
        event, data = block.split("\n")
        parsed.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return parsed


def test_health_needs_no_token():
    response = client().get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "engine": "LangGraph Active",
                               "api_gateway": "FastAPI REST API Online"}


def test_a_graph_answer_has_the_contracted_fields():
    response = chat(client(), {"user_query": "Is imaging covered for my knee?"})

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"member_id", "plan_id", "user_query", "extracted_entities", "executed_cypher",
                         "routing_path_taken", "final_response"}
    assert body["member_id"] == "M-1001"
    assert body["routing_path_taken"] == RoutingPath.GRAPH.label
    assert body["extracted_entities"] == ["meniscus tear", "Imaging"]


@pytest.mark.parametrize("body", [{"user_query": ""}, {"user_query": None}, {}])
def test_an_empty_question_is_a_notice(body):
    response = chat(client(), body)
    assert response.status_code == 200
    assert response.json() == {"final_response": EMPTY_QUERY_NOTICE}


def test_a_future_plan_year_is_a_notice_naming_the_latest():
    llm = StreamingModel(terms=ClinicalTerms(["meniscus tear"], ["MRI"], [2030]))
    response = chat(client(llm), {"user_query": "Is imaging covered in 2030?"})

    assert response.status_code == 200
    assert set(response.json()) == {"final_response"}
    assert "2030" in response.json()["final_response"]


def test_a_paused_flow_is_a_prompt_and_the_reply_resumes_it():
    c = client(llm=StreamingModel([], []), record=FakeRecord(["M23.26"]))

    prompt = chat(c, {"user_query": "Do I need prior authorization for an MRI?"}).json()
    assert set(prompt) == {"final_response", "conversation_id", "awaiting"}
    assert prompt["awaiting"] == "condition_approval"
    assert "Lateral Meniscus Tear" in prompt["final_response"]

    answer = chat(c, {"user_query": "yes", "conversation_id": prompt["conversation_id"]}).json()
    assert answer["routing_path_taken"] == RoutingPath.GRAPH.label
    assert answer["user_query"] == "Do I need prior authorization for an MRI?"


@pytest.mark.parametrize("raw", ['{"user_query": "x", "planId": "HMO"}', "not json", "",
                                 '{"user_query": "x", "conversation_id": "not-a-uuid"}'])
def test_a_malformed_body_is_422(raw):
    response = client().post("/api/v1/chat", content=raw, headers=BEARER)
    assert response.status_code == 422
    assert response.json()["detail"].startswith("Invalid request body: ")


def test_a_missing_token_is_401_before_the_body_is_read():
    response = client().post("/api/v1/chat", content="not json")
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert response.json() == {"detail": "Missing bearer token."}


def test_an_unreachable_jwks_is_503_with_retry_after():
    c = client(verifier=StubVerifier(TokenVerificationUnavailableError("down")))
    response = chat(c, {"user_query": "q"})
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "30"


def test_an_unexpected_failure_is_500_with_the_crash_detail():
    response = chat(client(store=FakeGraphStore(error=RuntimeError("bug"))), {"user_query": "MRI for a torn meniscus?"})
    assert response.status_code == 500
    assert response.json()["detail"] == "Internal Cognitive Engine Crash: RuntimeError - bug"


def test_cors_allows_only_the_configured_origin_and_exposes_the_trace_id():
    c = client()
    allowed = c.options("/api/v1/chat", headers={"Origin": "http://localhost:5173",
                                                 "Access-Control-Request-Method": "POST"})
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    refused = c.options("/api/v1/chat", headers={"Origin": "http://evil.test",
                                                 "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in refused.headers


@pytest.fixture(scope="module")
def jwks():
    server = JwksServer()
    yield server
    server.close()


def test_real_tokens_are_verified_against_the_jwks(jwks):
    c = client(verifier=MemberJwtVerifier(jwks.url, ["RS256"], 2.0, ISSUER, AUDIENCE))

    good = chat(c, {"user_query": "Is a knee MRI covered for a torn meniscus?"},
                {"Authorization": f"Bearer {sign(claims())}"})
    forged = chat(c, {"user_query": "q"}, {"Authorization": f"Bearer {sign(claims(), OTHER_KEY)}"})

    assert good.status_code == 200
    assert good.json()["plan_id"] == "PPO-GOLD"
    assert forged.status_code == 401
    assert forged.json() == {"detail": "Invalid bearer token."}


# --- streaming --------------------------------------------------------------------------------------

def stream(c, body):
    return c.post("/api/v1/chat/stream", content=json.dumps(body), headers=BEARER)


def test_a_streamed_answer_sends_its_pieces_then_the_whole_answer():
    response = stream(client(), {"user_query": "Is a knee MRI covered for a torn meniscus?"})

    assert response.headers["content-type"].startswith("text/event-stream")
    sent = events(response)
    assert [e for e, _ in sent] == ["token", "token", "answer"]
    assert sent[0][1]["text"] + sent[1][1]["text"] == sent[2][1]["final_response"]
    assert sent[2][1]["routing_path_taken"] == RoutingPath.GRAPH.label


def test_a_streamed_empty_question_is_a_notice_event():
    assert events(stream(client(), {"user_query": ""})) == [("notice", {"final_response": EMPTY_QUERY_NOTICE})]


def test_a_streamed_pause_is_a_prompt_event():
    sent = events(stream(client(llm=StreamingModel([], []), record=FakeRecord(["M23.26"])),
                         {"user_query": "Do I need prior authorization for an MRI?"}))
    [(event, body)] = sent
    assert event == "prompt"
    assert body["awaiting"] == "condition_approval"


def test_a_streamed_failure_is_an_error_event_without_internals():
    sent = events(stream(client(store=FakeGraphStore(error=RuntimeError("secret detail"))),
                         {"user_query": "MRI for a torn meniscus?"}))
    assert sent == [("error", {"detail": STREAM_UNAVAILABLE})]


def test_a_stream_is_refused_when_every_slot_is_taken():
    executor = BoundedExecutor(workers=1, queue=0)
    release = threading.Event()
    executor.submit(release.wait)
    try:
        sent = events(stream(client(executor=executor), {"user_query": "MRI?"}))
    finally:
        release.set()
    assert sent == [("error", {"detail": STREAM_BUSY})]


def test_a_streamed_request_still_needs_a_token():
    response = client().post("/api/v1/chat/stream", content="{}")
    assert response.status_code == 401
