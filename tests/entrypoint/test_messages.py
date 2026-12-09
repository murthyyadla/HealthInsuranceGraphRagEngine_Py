from myhealthinsure.domain.models import MemberPrompt, MemberPromptKind
from myhealthinsure.entrypoint.rest import messages


def test_asking_for_the_condition_lists_every_example():
    text = messages.prompt(MemberPrompt(
        "c-1", MemberPromptKind.NAME_CONDITION, ("Knee MRI Scan", "Brain MRI Scan"),
        ("Lateral Meniscus Tear", "Medial Meniscus Tear", "Epilepsy"))).final_response

    assert "the Knee MRI Scan or Brain MRI Scan for?" in text
    assert "for example: Lateral Meniscus Tear, Medial Meniscus Tear or Epilepsy." in text


def test_asking_for_the_condition_without_examples():
    text = messages.prompt(MemberPrompt("c-1", MemberPromptKind.NAME_CONDITION, ("Knee MRI Scan",), ())).final_response
    assert text.endswith("Reply with the condition.")
