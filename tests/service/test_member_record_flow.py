"""A question naming a procedure but no condition: the member approves the condition in their health
record, or names one, and the paused flow resumes with their reply."""

from datetime import timedelta

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from myhealthinsure.adapter.neo4j.term_matcher import OntologyTermMatcher
from myhealthinsure.domain.errors import MemberInputNeededError
from myhealthinsure.domain.models import AuthContext, CoverageQuestion, MemberPromptKind, RoutingPath
from myhealthinsure.domain.ports import NO_MEMBER_RECORD, NO_PLAN_CALENDAR, NO_TERM_MATCHER
from myhealthinsure.service.conversation_store import ConversationStore
from myhealthinsure.service.coverage_inquiry import REPLY_WINDOW, CoverageInquiryService
from myhealthinsure.service.in_memory_paused import InMemoryPausedConversations
from tests.support.fakes import (
    FakeCoverageLanguageModel,
    FakeGraphStore,
    FakeRecord,
    FakeRetriever,
    MovableClock,
    Vocabulary,
)

AUTH = AuthContext("M-1001", "PPO-Gold")
OTHER_MEMBER = AuthContext("M-2002", "PPO-Gold")
MRI_ONLY = "Do I need prior authorization for an MRI?"
MRI_RULE = {"condition": "Lateral Meniscus Tear", "procedure": "Knee MRI Scan"}
HANDBOOK = ["Imaging: prior authorization may be required"]


class Flow:
    def __init__(self) -> None:
        self.llm = FakeCoverageLanguageModel([], [])
        self.store = FakeGraphStore([MRI_RULE])
        self.retriever = FakeRetriever(HANDBOOK)
        self.clock = MovableClock()
        self.lateral_tear = FakeRecord(["M23.26", "E11.9"])
        self.nothing_known = FakeRecord(["E11.9"])
        # Kept across service instances, like a database: a new instance is a restarted API.
        self.paused = InMemoryPausedConversations()
        self.conversations = ConversationStore(InMemorySaver(), self.paused)

    def service(self, matcher=None, record=None):
        return CoverageInquiryService.build(
            self.llm, self.store, self.retriever, matcher or Vocabulary(), NO_PLAN_CALENDAR,
            record if record is not None else self.lateral_tear, self.clock, self.conversations)


@pytest.fixture
def flow():
    return Flow()


def prompt_for(service, text, auth=AUTH, conversation_id=None):
    with pytest.raises(MemberInputNeededError) as raised:
        service.answer(CoverageQuestion(text), auth, conversation_id)
    return raised.value.prompt


def reply(service, text, conversation_id):
    return service.answer(CoverageQuestion(text), AUTH, conversation_id)


def test_the_records_condition_is_proposed_and_used_only_once_the_member_approves(flow):
    service = flow.service()

    prompt = prompt_for(service, MRI_ONLY)

    assert prompt.kind is MemberPromptKind.CONFIRM_RECORD_CONDITION
    assert prompt.procedures == ("Knee MRI Scan",)
    assert prompt.conditions == ("Lateral Meniscus Tear",)
    assert flow.lateral_tear.members == ["M-1001"]
    assert flow.store.searches == [], "nothing is searched before the member approves"
    assert flow.llm.graph_answers == []

    result = reply(service, "Yes", prompt.conversation_id)

    assert result.routing_path is RoutingPath.GRAPH
    assert result.question == MRI_ONLY
    assert flow.store.searches == [["Knee MRI Scan", "Lateral Meniscus Tear"]]
    assert len(flow.lateral_tear.members) == 1, "the record is read once, before the pause"
    [graph_question] = flow.llm.graph_questions
    assert graph_question.startswith(MRI_ONLY)
    assert "confirmed" in graph_question and "Lateral Meniscus Tear" in graph_question
    assert len(flow.paused) == 0


def test_a_flow_paused_before_a_restart_resumes_in_the_new_instance(flow):
    approval = prompt_for(flow.service(), MRI_ONLY)

    restarted = flow.service()
    result = reply(restarted, "yes", approval.conversation_id)

    assert result.routing_path is RoutingPath.GRAPH
    assert flow.store.searches == [["Knee MRI Scan", "Lateral Meniscus Tear"]]
    assert len(flow.lateral_tear.members) == 1, "resumed, not rerun"


def test_a_finished_flows_state_is_dropped(flow):
    approval = prompt_for(flow.service(), MRI_ONLY)
    reply(flow.service(), "yes", approval.conversation_id)

    config = {"configurable": {"thread_id": approval.conversation_id}}
    assert flow.conversations.checkpoints.get_tuple(config) is None


def test_declined_the_member_is_asked_which_condition_then_it_is_used(flow):
    service = flow.service()
    approval = prompt_for(service, MRI_ONLY)

    which = prompt_for(service, "no", AUTH, approval.conversation_id)

    assert which.kind is MemberPromptKind.NAME_CONDITION
    assert which.conversation_id == approval.conversation_id
    assert which.conditions == ("Lateral Meniscus Tear", "Medial Meniscus Tear")
    assert flow.store.searches == []

    reply(service, "the medial meniscus", which.conversation_id)

    assert flow.store.searches == [["Knee MRI Scan", "Medial Meniscus Tear"]]
    [graph_question] = flow.llm.graph_questions
    assert "The member said the question is about this condition: Medial Meniscus Tear" in graph_question


def test_naming_another_condition_instead_of_approving_uses_that_one(flow):
    service = flow.service()
    approval = prompt_for(service, MRI_ONLY)

    reply(service, "It's for a medial tear", approval.conversation_id)

    assert flow.store.searches == [["Knee MRI Scan", "Medial Meniscus Tear"]]


def test_with_no_condition_the_graph_knows_the_member_is_asked_which_one(flow):
    service = flow.service(record=flow.nothing_known)

    which = prompt_for(service, MRI_ONLY)

    assert which.kind is MemberPromptKind.NAME_CONDITION
    assert flow.store.searches == []

    result = reply(service, "a torn meniscus", which.conversation_id)

    assert result.routing_path is RoutingPath.GRAPH
    assert flow.store.searches == [["Knee MRI Scan", "Lateral Meniscus Tear"]]


def test_not_knowing_the_condition_searches_without_one(flow):
    service = flow.service(record=flow.nothing_known)
    which = prompt_for(service, MRI_ONLY)

    reply(service, "I don't know", which.conversation_id)

    assert flow.store.searches == [["Knee MRI Scan"]]
    assert len(flow.paused) == 0


def test_a_new_question_instead_of_a_reply_starts_over_and_drops_the_paused_flow(flow):
    service = flow.service()
    approval = prompt_for(service, MRI_ONLY)

    result = reply(service, "Is an MRI covered for a torn meniscus?", approval.conversation_id)

    assert result.question == "Is an MRI covered for a torn meniscus?"
    assert flow.store.searches == [["Lateral Meniscus Tear", "Knee MRI Scan"]]
    assert len(flow.paused) == 0


def test_another_members_conversation_id_does_not_resume_their_flow(flow):
    service = flow.service()
    approval = prompt_for(service, MRI_ONLY)

    their_own = service.answer(CoverageQuestion("yes"), OTHER_MEMBER, approval.conversation_id)

    assert their_own.question == "yes", "answered as a question of their own"
    assert their_own.routing_path is RoutingPath.HANDBOOK
    assert flow.store.searches == []
    assert len(flow.paused) == 1, "the first member's flow still waits"


def test_a_reply_after_the_window_is_a_new_question(flow):
    service = flow.service()
    approval = prompt_for(service, MRI_ONLY)
    flow.clock.now += REPLY_WINDOW + timedelta(seconds=1)

    result = reply(service, "yes", approval.conversation_id)

    assert result.question == "yes", "answered as a new question"
    assert flow.store.searches == [], "the expired flow is not resumed"
    assert len(flow.paused) == 0


def test_an_unreadable_record_searches_with_the_questions_terms_without_asking(flow):
    service = flow.service(record=FakeRecord(unavailable=True))

    result = reply(service, MRI_ONLY, None)

    assert flow.store.searches == [["Knee MRI Scan"]]
    assert result.routing_path is RoutingPath.GRAPH
    assert flow.llm.graph_questions == [MRI_ONLY]


def test_a_question_naming_the_condition_does_not_read_the_record(flow):
    reply(flow.service(), "Is an MRI covered for a torn meniscus?", None)

    assert flow.lateral_tear.members == []
    assert flow.store.searches == [["Lateral Meniscus Tear", "Knee MRI Scan"]]


def test_terms_only_the_model_found_do_not_read_the_record(flow):
    model = FakeCoverageLanguageModel([], ["CT scan"])

    CoverageInquiryService.build(model, flow.store, flow.retriever, NO_TERM_MATCHER, NO_PLAN_CALENDAR,
                                 flow.lateral_tear, flow.clock).answer(CoverageQuestion("Is a CT scan covered?"), AUTH)

    assert flow.lateral_tear.members == []
    assert flow.store.searches == [["CT scan"]]


def test_without_a_record_the_member_is_asked_which_condition_instead_of_guessing(flow):
    """Regression: with no health record configured, "an MRI" was searched as the knee MRI rule and the
    answer step judged at random whether that rule applied, so the same question went to the graph
    or the handbook from one run to the next."""
    service = flow.service(record=NO_MEMBER_RECORD)

    which = prompt_for(service, MRI_ONLY)

    assert which.kind is MemberPromptKind.NAME_CONDITION
    assert which.procedures == ("Knee MRI Scan",)
    assert which.conditions
    assert flow.store.searches == []

    result = reply(service, "lateral meniscus tear", which.conversation_id)

    assert result.routing_path is RoutingPath.GRAPH
    assert flow.store.searches == [["Knee MRI Scan", "Lateral Meniscus Tear"]]
    assert len(flow.paused) == 0


def test_without_a_record_a_question_naming_the_condition_is_answered_straight_away(flow):
    result = reply(flow.service(record=NO_MEMBER_RECORD), "Is an MRI covered for a torn meniscus?", None)

    assert result.routing_path is RoutingPath.GRAPH
    assert flow.store.searches == [["Lateral Meniscus Tear", "Knee MRI Scan"]]


def test_an_mri_of_a_body_site_the_graph_has_no_rules_for_goes_to_the_handbook_without_asking(flow):
    result = reply(flow.service(record=NO_MEMBER_RECORD), "Is a shoulder MRI covered?", None)

    assert result.routing_path is RoutingPath.HANDBOOK
    assert flow.store.searches == []
    assert flow.llm.extractions == []
    assert len(flow.paused) == 0


# --- Several MRIs: the condition says which one ---------------------------------------------------

def test_the_condition_the_member_names_picks_the_mri(flow):
    service = flow.service(matcher=OntologyTermMatcher(), record=NO_MEMBER_RECORD)

    which = prompt_for(service, MRI_ONLY)
    reply(service, "a torn rotator cuff", which.conversation_id)

    assert len(which.procedures) == 6
    assert {"Lateral Meniscus Tear", "Rotator Cuff Tear", "Lumbar Disc Herniation", "Epilepsy"} <= set(which.conditions)
    assert flow.store.searches == [["Shoulder MRI Scan", "Rotator Cuff Tear"]]


def test_the_records_condition_picks_the_mri_the_member_is_asked_about(flow):
    service = flow.service(matcher=OntologyTermMatcher(), record=FakeRecord(["G40.909"]))

    approval = prompt_for(service, MRI_ONLY)
    reply(service, "yes", approval.conversation_id)

    assert approval.procedures == ("Brain MRI Scan",)
    assert flow.store.searches == [["Brain MRI Scan", "Epilepsy"]]


def test_a_record_condition_unrelated_to_the_procedure_is_not_proposed(flow):
    service = flow.service(matcher=OntologyTermMatcher(), record=FakeRecord(["G40.909"]))

    which = prompt_for(service, "Is a knee MRI covered?")

    assert which.kind is MemberPromptKind.NAME_CONDITION
    assert which.conditions == ("Lateral Meniscus Tear", "Medial Meniscus Tear")


def test_a_shared_condition_name_in_the_reply_means_the_one_for_the_mri_asked_about(flow):
    service = flow.service(matcher=OntologyTermMatcher(), record=NO_MEMBER_RECORD)

    which = prompt_for(service, "Is an MRI of my neck covered?")
    reply(service, "a herniated disc", which.conversation_id)

    assert flow.store.searches == [["Cervical Spine MRI Scan", "Cervical Disc Herniation"]]
