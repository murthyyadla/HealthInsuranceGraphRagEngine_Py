"""The paused_conversation and answer_audit tables (on SQLite), the handbook metadata, retriever and Chroma
index, and a real-Postgres round trip when TEST_POSTGRES_URL is set."""

import json
import os
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest

from myhealthinsure.adapter.postgres.answer_audit import SqlAnswerAuditLog
from myhealthinsure.adapter.postgres.paused_conversations import SqlPausedConversations
from myhealthinsure.adapter.postgres.sql import SqliteDatabase
from myhealthinsure.adapter.vectorstore import metadata
from myhealthinsure.adapter.vectorstore.chroma import ChromaApi, ChromaHandbookIndex
from myhealthinsure.adapter.vectorstore.metadata import Chunk
from myhealthinsure.adapter.vectorstore.retriever import VectorStoreHandbookRetriever
from myhealthinsure.config import Settings
from myhealthinsure.domain.errors import HandbookUnavailableError, MemberInputNeededError
from myhealthinsure.domain.models import (
    AnswerAuditEntry,
    AuthContext,
    CoverageQuestion,
    MemberPromptKind,
    PausedConversation,
    RoutingPath,
)

T0 = datetime(2026, 6, 1, tzinfo=UTC)


# --- paused_conversation ------------------------------------------------------------------------------

@pytest.fixture
def paused():
    return SqlPausedConversations(SqliteDatabase()).create_table()


def test_a_saved_conversation_is_claimed_once_by_its_member_with_everything_intact(paused):
    saved = PausedConversation("c1", "M-1", MemberPromptKind.CONFIRM_RECORD_CONDITION, T0)
    paused.save(saved)

    assert paused.claim("c1", "M-2") is None, "another member's"
    assert paused.claim("c1", "M-1") == saved
    assert paused.claim("c1", "M-1") is None, "already claimed"


def test_expired_conversations_are_removed_and_the_rest_kept(paused):
    paused.save(PausedConversation("old", "M-1", MemberPromptKind.NAME_CONDITION, T0))
    paused.save(PausedConversation("new", "M-1", MemberPromptKind.NAME_CONDITION, T0 + timedelta(seconds=600)))

    assert paused.remove_expired(T0 + timedelta(seconds=1)) == ["old"]
    assert paused.claim("new", "M-1") is not None


def test_creating_the_table_twice_is_harmless(paused):
    paused.create_table()


# --- answer_audit ---------------------------------------------------------------------------------

def audit_rows(db):
    with db.connection() as connection:
        cursor = connection.execute("SELECT * FROM answer_audit")
        names = [c[0] for c in cursor.description]
        return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


def test_an_answer_is_kept_with_its_evidence_model_prompt_version_and_trace():
    db = SqliteDatabase()
    log = SqlAnswerAuditLog(db, "gpt-5-mini", "2026-12-09", lambda: "trace-abc").create_table()

    log.record(AnswerAuditEntry(
        datetime(2026, 6, 1, 12, tzinfo=UTC), "M-1001", "PPO-Gold", "conv-1",
        "Do I need prior authorization for an MRI?", RoutingPath.GRAPH, (2027,),
        ("Knee MRI Scan", "Lateral Meniscus Tear"),
        ({"coinsurance": 0.25, "priorAuth": True, "validFrom": date(2027, 1, 1)},),
        "", True, "health_record", ("Lateral Meniscus Tear",), "Yes, prior authorization is required."))

    [row] = audit_rows(db)
    assert row["member_id"] == "M-1001"
    assert row["conversation_id"] == "conv-1"
    assert row["trace_id"] == "trace-abc"
    assert row["routing_path"] == RoutingPath.GRAPH.label
    assert row["plan_years"] == "[2027]"
    assert row["terms"] == '["Knee MRI Scan","Lateral Meniscus Tear"]'
    assert '"coinsurance":0.25' in row["graph_records"]
    assert '"priorAuth":true' in row["graph_records"]
    assert "2027-01-01" in row["graph_records"]
    assert row["member_record_read"] == 1
    assert row["condition_source"] == "health_record"
    assert row["added_conditions"] == '["Lateral Meniscus Tear"]'
    assert row["model"] == "gpt-5-mini"
    assert row["prompt_version"] == "2026-12-09"
    assert row["answer"] == "Yes, prior authorization is required."


def test_outside_a_trace_the_trace_id_is_empty():
    db = SqliteDatabase()
    log = SqlAnswerAuditLog(db, "m", "v", lambda: None).create_table()
    log.record(AnswerAuditEntry(datetime.fromtimestamp(0, UTC), "M-1", "P", "c", "q", RoutingPath.HANDBOOK,
                                (), (), (), "passage", False, "", (), "a"))

    [row] = audit_rows(db)
    assert row["trace_id"] is None
    assert row["handbook_context"] == "passage"


# --- handbook metadata ----------------------------------------------------------------------------

def tagged(text):
    [chunk] = metadata.tag([Chunk(text, {"page_number": 3})], "ppo-gold")
    return chunk.metadata


def test_every_chunk_carries_the_seeded_plan_id_and_keeps_its_own_metadata():
    result = tagged("Annual deductible: $500")
    assert result["plan_id"] == "PPO-Gold"
    assert result["plan_key"] == "ppo-gold"
    assert result["page_number"] == 3
    assert not {"condition_ids", "icd10_codes", "procedure_ids", "cpt_codes"} & result.keys()


def test_a_chunk_mentioning_a_procedure_by_alias_carries_its_id_and_cpt_code():
    result = tagged("Knee MRI: 20% coinsurance after deductible")
    assert (result["procedure_ids"], result["cpt_codes"]) == ("P002", "73721")
    assert "condition_ids" not in result


def test_a_chunk_mentioning_conditions_carries_every_match_in_ontology_order():
    result = tagged("Medial meniscus tear or any meniscal tear; knee arthroscopy needs approval")
    assert (result["condition_ids"], result["icd10_codes"]) == ("C001,C002", "M23.26,M23.23")
    assert (result["procedure_ids"], result["cpt_codes"]) == ("P001", "29881")


def test_aliases_match_in_the_plural_and_only_as_whole_words():
    assert tagged("Imaging (CT/PET scans, MRIs) deductible does not apply")["procedure_ids"] == (
        "P002,P003,P004,P005,P006,P007")
    assert tagged("Meniscal tears are covered")["condition_ids"] == "C001,C002"
    assert "procedure_ids" not in tagged("Chemrich supplements are not covered")


def test_a_plan_the_graph_does_not_seed_is_rejected():
    with pytest.raises(ValueError, match=r"HMO-Silver.*PPO-Gold"):
        metadata.tag([Chunk("x")], "HMO-Silver")


# --- retriever and Chroma -------------------------------------------------------------------------

class FakeStore:
    def __init__(self, passages=(), error=None):
        self.passages, self.error, self.searches = list(passages), error, []

    def similarity_search(self, query, k, where):
        self.searches.append((query, k, where))
        if self.error:
            raise self.error
        return self.passages


def test_a_missing_index_returns_no_passages():
    assert VectorStoreHandbookRetriever(lambda: None, 2).retrieve("PPO-Gold", "knee MRI") == []


def test_returns_the_top_k_passages_of_the_members_plan_ignoring_case():
    store = FakeStore(["MRI: 20% coinsurance", "Copay $250"])

    passages = VectorStoreHandbookRetriever(lambda: store, 2).retrieve("PPO-GOLD", "knee MRI")

    assert passages == ["MRI: 20% coinsurance", "Copay $250"]
    assert store.searches == [("knee MRI", 2, {"plan_key": {"$eq": "ppo-gold"}})]


def test_enough_passages_are_read_by_default_to_include_one_ranked_third():
    # Regression: "What is the family deductible?" was answered $9,800, the drug deductible. The passage
    # with the overall one ($6,500) ranked third, and only two were read.
    assert Settings.model_fields["retriever_k"].default > 3


def test_an_unreadable_index_raises_handbook_unavailable():
    retriever = VectorStoreHandbookRetriever(lambda: FakeStore(error=RuntimeError("index corrupt")), 2)
    with pytest.raises(HandbookUnavailableError, match=r"^RuntimeError: index corrupt$"):
        retriever.retrieve("PPO-Gold", "q")


def test_an_unreachable_chroma_raises_handbook_unavailable():
    def unreachable():
        raise httpx.ConnectError("Connection refused")

    with pytest.raises(HandbookUnavailableError, match="Connection refused"):
        VectorStoreHandbookRetriever(unreachable, 2).retrieve("PPO-Gold", "q")


class FakeEmbeddings:
    def embed_query(self, text):
        return [0.1, 0.2]

    def embed_documents(self, texts):
        return [[0.1, 0.2] for _ in texts]


def test_a_chroma_index_without_the_collection_is_empty_and_creates_nothing():
    methods = []

    def handle(request):
        methods.append(request.method)
        return httpx.Response(404, json={"error": "NotFoundError"})

    api = ChromaApi("http://chroma.test", 2.0, httpx.MockTransport(handle))
    assert ChromaHandbookIndex(api, FakeEmbeddings(), "t", "d", "langchain")() is None
    assert methods == ["GET"]


def test_a_chroma_query_sends_the_embedding_and_the_plan_filter():
    bodies = []

    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json={"id": "col-1", "name": "langchain"})
        bodies.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"documents": [["MRI: 20%"]]})

    api = ChromaApi("http://chroma.test", 2.0, httpx.MockTransport(handle))
    store = ChromaHandbookIndex(api, FakeEmbeddings(), "t", "d", "langchain")()

    assert store.similarity_search("knee MRI", 2, {"plan_key": {"$eq": "ppo-gold"}}) == ["MRI: 20%"]
    [(path, body)] = bodies
    assert path == "/api/v2/tenants/t/databases/d/collections/col-1/query"
    assert body["query_embeddings"] == [[0.1, 0.2]]
    assert body["n_results"] == 2
    assert body["where"] == {"plan_key": {"$eq": "ppo-gold"}}


# --- real Postgres --------------------------------------------------------------------------------

@pytest.mark.postgres
@pytest.mark.skipif(not os.environ.get("TEST_POSTGRES_URL"), reason="TEST_POSTGRES_URL not set")
def test_a_paused_flow_resumes_through_a_new_connection_pool():
    from myhealthinsure.adapter.neo4j.term_matcher import OntologyTermMatcher
    from myhealthinsure.adapter.postgres.conversations import PostgresConversations
    from myhealthinsure.domain.ports import NO_PLAN_CALENDAR
    from myhealthinsure.service.conversation_store import ConversationStore
    from myhealthinsure.service.coverage_inquiry import CoverageInquiryService
    from tests.support.fakes import FakeCoverageLanguageModel, FakeGraphStore, FakeRecord, FakeRetriever

    auth = AuthContext("M-IT-1", "PPO-Gold")
    store = FakeGraphStore([{"condition": "Lateral Meniscus Tear", "procedure": "Knee MRI Scan"}])

    def connect():
        return PostgresConversations(os.environ["TEST_POSTGRES_URL"],
                                     os.environ.get("TEST_POSTGRES_USER", "myhealthinsure"),
                                     os.environ.get("TEST_POSTGRES_PASSWORD", "myhealthinsure"), 5.0)

    def service(postgres):
        return CoverageInquiryService.build(
            FakeCoverageLanguageModel([], []), store, FakeRetriever(), OntologyTermMatcher(), NO_PLAN_CALENDAR,
            FakeRecord(["M23.26"]), conversations=ConversationStore(postgres.checkpoints, postgres.paused))

    before = connect()
    try:
        with pytest.raises(MemberInputNeededError) as raised:
            service(before).answer(CoverageQuestion("Do I need prior authorization for an MRI?"), auth)
    finally:
        before.close()
    prompt = raised.value.prompt

    after = connect()
    try:
        answer = service(after).answer(CoverageQuestion("yes"), auth, prompt.conversation_id)
        assert answer.routing_path is RoutingPath.GRAPH
        assert store.searches == [["Knee MRI Scan", "Lateral Meniscus Tear"]]
        assert after.paused.claim(prompt.conversation_id, auth.member_id) is None
    finally:
        after.close()


# --- The handbook's plan name -----------------------------------------------------------------------

def test_the_pdfs_plan_name_becomes_the_name_of_the_plan_the_chunks_are_tagged_with():
    from myhealthinsure.adapter.vectorstore.indexer import named_for_plan
    from myhealthinsure.adapter.vectorstore.metadata import Chunk

    header = ("Cigna Health and Life Insurance Co.: Connect Silver 3250/4900 Indiv Medical/Rx Deductible "
              "Coverage for: Individual & Family")
    wrapped = "Plan: Connect Silver\n3250/4900 Indiv\nMedical/Rx Deductible. Cigna Healthcare customers, call us."
    pages = [Chunk(header, {"page_number": 1}), Chunk(wrapped, {"page_number": 2}), Chunk("No name here.", {})]

    renamed = named_for_plan(pages, "PPO-Gold")

    assert renamed[0].text == "Boston Health and Life Insurance Co.: PPO Gold Coverage for: Individual & Family"
    assert renamed[1].text == "Plan: PPO Gold. Boston Healthcare customers, call us."
    assert renamed[2] is pages[2]
    assert renamed[0].metadata == {"page_number": 1}


def test_the_insurers_brand_becomes_boston_except_in_its_web_and_email_addresses():
    from myhealthinsure.adapter.vectorstore.indexer import named_for_plan
    from myhealthinsure.adapter.vectorstore.metadata import Chunk

    source = "Cigna Health and\nLife Insurance Co.: see www.cigna.com or ACAGrievance@CignaHealthcare.com"
    [page] = named_for_plan([Chunk(source, {})], "PPO-Gold")

    assert page.text == (
        "Boston Health and\nLife Insurance Co.: see www.cigna.com or ACAGrievance@CignaHealthcare.com")


def test_the_handbook_and_the_graph_name_the_same_plan_by_default():
    from myhealthinsure.adapter.neo4j import ontology
    from myhealthinsure.config import Settings

    assert Settings(_env_file=None).handbook_plan_id == ontology.PPO_GOLD == "PPO-Gold"
    assert ontology.PPO_GOLD in ontology.PLANS


def test_the_pdfs_plan_type_becomes_the_plans_type():
    from myhealthinsure.adapter.neo4j import ontology
    from myhealthinsure.adapter.vectorstore.indexer import named_for_plan
    from myhealthinsure.adapter.vectorstore.metadata import Chunk

    header = Chunk("Coverage for: Individual & Family | Plan Type: EPO \nThe SBC shows", {})
    wrapped = Chunk("Plan Type:\nEPO, and an EPOCH note stays.", {})

    renamed = named_for_plan([header, wrapped], "PPO-Gold")

    assert ontology.PPO_GOLD_PLAN_TYPE == "PPO"
    assert renamed[0].text == "Coverage for: Individual & Family | Plan Type: PPO \nThe SBC shows"
    assert renamed[1].text == "Plan Type:\nPPO, and an EPOCH note stays."


def test_every_chunk_is_tagged_with_its_plans_name():
    tagged = metadata.tag([Chunk("Deductible: $4,900", {"page_number": 3})], "PPO-Gold")
    assert tagged[0].metadata["plan_id"] == "PPO-Gold"
    assert tagged[0].metadata["plan_name"] == "PPO Gold"


def test_every_chunk_is_tagged_with_its_plans_type():
    tagged = metadata.tag([Chunk("Deductible: $4,900", {"page_number": 3})], "PPO-Gold")
    assert tagged[0].metadata["plan_type"] == "PPO"


def test_a_plan_without_a_type_gets_no_type_field(monkeypatch):
    from myhealthinsure.adapter.neo4j import ontology

    monkeypatch.setattr(ontology, "PLAN_TYPES", {})
    tagged = metadata.tag([Chunk("Deductible: $4,900", {})], "PPO-Gold")
    assert "plan_type" not in tagged[0].metadata  # Chroma refuses None metadata values
