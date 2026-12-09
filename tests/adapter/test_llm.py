"""MarkerGate, and the LangChain adapter driven by a fake chat model."""

import pytest

from myhealthinsure.adapter.llm import prompts
from myhealthinsure.adapter.llm.langchain_model import NO_APPLICABLE_RULE, LangChainCoverageLanguageModel
from myhealthinsure.adapter.llm.marker_gate import MarkerGate
from tests.support.fakes import fake_chat

# --- MarkerGate -------------------------------------------------------------------------------------


@pytest.fixture
def gate():
    passed: list[str] = []
    g = MarkerGate("NO_APPLICABLE_RULE", passed.append)
    g.passed = passed
    return g


def feed(gate, *pieces):
    for piece in pieces:
        gate.accept(piece)
    gate.finish()


def test_an_answer_is_passed_on_as_soon_as_it_cant_be_the_marker(gate):
    feed(gate, "Cov", "ered: 20%", " coinsurance")
    assert "".join(gate.passed) == "Covered: 20% coinsurance"
    assert gate.passed[0] == "Cov"
    assert not gate.declined


def test_the_marker_split_across_pieces_passes_nothing_on(gate):
    feed(gate, "  NO_AP", "PLICABLE", "_RULE")
    assert gate.passed == []
    assert gate.declined


def test_an_answer_that_starts_like_the_marker_but_isnt_is_passed_on_whole(gate):
    feed(gate, "NO_", "APPLICABLE is not what I mean")
    assert "".join(gate.passed) == "NO_APPLICABLE is not what I mean"
    assert not gate.declined


def test_a_short_answer_held_back_until_the_end_is_still_passed_on(gate):
    feed(gate, "NO_")
    assert gate.passed == ["NO_"]
    assert not gate.declined


def test_an_answer_that_only_mentions_the_marker_later_is_an_answer(gate):
    feed(gate, "Covered. ", "Not NO_APPLICABLE_RULE.")
    assert "".join(gate.passed) == "Covered. Not NO_APPLICABLE_RULE."


# --- LangChainCoverageLanguageModel ----------------------------------------------------------------


def test_answer_steps_get_their_options_and_term_extraction_keeps_the_model_defaults():
    model = fake_chat()
    llm = LangChainCoverageLanguageModel(model, answer_options={"reasoning_effort": "low"})

    llm.extract_terms("Is a knee MRI covered?")
    llm.answer_from_graph("q", [{"rule": "R001"}])
    llm.answer_from_handbook("q", "MRI: covered")

    assert model.options_by_kind["synthesis"].get("reasoning_effort") == "low"
    assert "reasoning_effort" not in model.options_by_kind["extract"]


def test_term_extraction_gets_its_own_options_and_a_strict_json_schema():
    model = fake_chat()
    llm = LangChainCoverageLanguageModel(model, {"reasoning_effort": "minimal"}, {"reasoning_effort": "low"})

    llm.extract_terms("Is a knee MRI covered?")
    llm.answer_from_handbook("q", "MRI: covered")

    assert model.options_by_kind["extract"]["reasoning_effort"] == "minimal"
    assert model.options_by_kind["extract"]["response_format"]["type"] == "json_schema"
    assert model.options_by_kind["synthesis"]["reasoning_effort"] == "low"


def test_without_options_every_step_keeps_the_model_defaults():
    model = fake_chat()
    llm = LangChainCoverageLanguageModel(model)

    llm.extract_terms("q")
    llm.answer_from_handbook("q", "ctx")

    assert "reasoning_effort" not in model.options_by_kind["extract"]
    assert model.options_by_kind["synthesis"] == {}


def test_a_streamed_handbook_answer_arrives_in_pieces_and_whole():
    model = fake_chat()
    pieces: list[str] = []

    answer = LangChainCoverageLanguageModel(model).stream_answer_from_handbook("q", "MRI: covered", pieces.append)

    assert model.streamed_calls == 1
    assert len(pieces) > 1
    assert "".join(pieces) == answer
    assert "MRI: covered" in answer


def test_a_streamed_graph_answer_arrives_in_pieces():
    pieces: list[str] = []
    answer = LangChainCoverageLanguageModel(fake_chat()).stream_answer_from_graph(
        "q", [{"rule": "20% coinsurance"}], pieces.append)

    assert answer is not None
    assert "".join(pieces) == answer
    assert "20% coinsurance" in answer


def test_a_streamed_graph_answer_that_declines_streams_nothing():
    pieces: list[str] = []
    answer = LangChainCoverageLanguageModel(fake_chat(graph_answer_reply=NO_APPLICABLE_RULE)).stream_answer_from_graph(
        "shoulder MRI?", [{"procedure": "Knee MRI Scan"}], pieces.append)

    assert answer is None
    assert pieces == []


def test_without_a_token_sink_answers_are_not_streamed():
    model = fake_chat()
    LangChainCoverageLanguageModel(model).answer_from_handbook("q", "ctx")
    assert model.streamed_calls == 0


def test_extracts_structured_terms():
    terms = LangChainCoverageLanguageModel(fake_chat()).extract_terms("Is a knee MRI covered for a meniscus tear?")

    assert terms.symptoms == ("meniscus tear",)
    assert terms.benefits == ("Imaging",)
    assert terms.plan_years == ()


def test_extracts_the_plan_years_a_question_names_keeping_only_plausible_years():
    # 73721 is a CPT code and 150 a copay: neither is a plan year.
    model = fake_chat(symptoms=["torn meniscus"], benefits=["Imaging (MRI)"], plan_years=[2026, 2025, 2026, 73721, 150])
    assert LangChainCoverageLanguageModel(model).extract_terms("Compare 2026 and 2025").plan_years == (2025, 2026)


def test_at_most_five_plan_years_are_kept():
    model = fake_chat(plan_years=[2020, 2021, 2022, 2023, 2024, 2025, 2026])
    assert LangChainCoverageLanguageModel(model).extract_terms("every year").plan_years == (
        2020, 2021, 2022, 2023, 2024)


def test_malformed_extraction_output_means_no_terms():
    model = fake_chat()
    model.symptoms = "not a list"  # type: ignore[assignment]
    assert LangChainCoverageLanguageModel(model).extract_terms("q").is_empty()


def test_graph_records_with_braces_reach_the_prompt_verbatim():
    model = fake_chat()
    answer = LangChainCoverageLanguageModel(model).answer_from_graph("Is it covered?", [{"rule": "{prior auth} $250"}])

    assert "{prior auth} $250" in answer
    [prompt] = model.synthesis_prompts
    assert "Graph Payload:" in prompt


def test_handbook_context_reaches_the_prompt():
    model = fake_chat()
    LangChainCoverageLanguageModel(model).answer_from_handbook("q", "MRI: 20% coinsurance after deductible")
    [prompt] = model.synthesis_prompts
    assert "Vector Context:\nMRI: 20% coinsurance after deductible" in prompt


def test_graph_answers_are_told_to_stay_within_the_matched_condition_and_procedure_and_handbook_ones_are_not():
    model = fake_chat()
    llm = LangChainCoverageLanguageModel(model)
    llm.answer_from_graph("Is a shoulder MRI covered?", [{"procedure": "Knee MRI Scan"}])
    llm.answer_from_handbook("q", "ctx")

    graph_prompt, handbook_prompt = model.synthesis_prompts
    assert prompts.GRAPH_RECORD_SCOPE in graph_prompt
    assert NO_APPLICABLE_RULE in graph_prompt
    assert prompts.GRAPH_RECORD_SCOPE not in handbook_prompt


@pytest.mark.parametrize("reply", ["NO_APPLICABLE_RULE", "  NO_APPLICABLE_RULE.\n"])
def test_graph_answer_is_empty_when_the_model_says_no_record_applies(reply):
    llm = LangChainCoverageLanguageModel(fake_chat(graph_answer_reply=reply))
    assert llm.answer_from_graph("Is a shoulder MRI covered?", [{"procedure": "Knee MRI Scan"}]) is None


def test_an_answer_that_only_mentions_the_marker_is_still_an_answer():
    reply = "For a knee MRI: prior authorization required. (Not NO_APPLICABLE_RULE.)"
    llm = LangChainCoverageLanguageModel(fake_chat(graph_answer_reply=reply))
    assert llm.answer_from_graph("Is a knee MRI covered?", [{"procedure": "Knee MRI Scan"}]) == reply


@pytest.mark.parametrize("closing", ["\n\nNO_APPLICABLE_RULE", "\nNO_APPLICABLE_RULE.\n"])
def test_a_marker_closing_an_answer_is_dropped_whole_and_streamed(closing):
    # Regression: the model answered, then added the marker on a last line, and members saw it.
    answer = "Plan year 2026:\n- MRI\n- 45% coinsurance"
    llm = LangChainCoverageLanguageModel(fake_chat(graph_answer_reply=answer + closing))
    pieces: list[str] = []

    assert llm.answer_from_graph("q", [{}]) == answer
    assert llm.stream_answer_from_graph("q", [{}], pieces.append) == answer
    assert "".join(pieces) == answer


def test_a_streamed_line_that_only_starts_like_the_marker_is_passed_on():
    answer = "Covered.\nNO_APPLICABLE fees.\n"
    pieces: list[str] = []
    llm = LangChainCoverageLanguageModel(fake_chat(graph_answer_reply=answer))

    assert llm.stream_answer_from_graph("q", [{}], pieces.append) == answer
    assert "".join(pieces) == answer


def test_the_handbook_prompt_names_the_insurer_so_it_isnt_guessed_from_a_web_address():
    """Regression: passages with www.cigna.com but no insurer name were answered "Cigna"."""
    assert "The member's insurer is Boston Health and Life Insurance Co." in prompts.HANDBOOK_ANSWER_SYSTEM
