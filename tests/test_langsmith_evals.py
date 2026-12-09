"""The eval runner's LangSmith mode: keeping dataset.json as a dataset, and grading answers there."""

import uuid
from types import SimpleNamespace

from evals import run_evals

MRI = {"id": "mri", "question": "Is an MRI covered?", "route": "GRAPH", "facts": [["25%"]], "forbid": ["$250"]}
GENERIC = {"id": "generic", "question": "Generic drug copay?", "route": "HANDBOOK", "facts": [["$3"]]}


class FakeClient:
    """The few LangSmith Client calls sync_dataset makes, kept in memory."""

    def __init__(self, examples=None):
        self.dataset = SimpleNamespace(id=uuid.uuid4()) if examples is not None else None
        self.examples = examples or []
        self.calls = []

    def has_dataset(self, *, dataset_name):
        return self.dataset is not None

    def read_dataset(self, *, dataset_name):
        return self.dataset

    def create_dataset(self, name, *, description=None):
        self.calls.append(("create_dataset", name))
        self.dataset = SimpleNamespace(id=uuid.uuid4())
        return self.dataset

    def list_examples(self, *, dataset_id):
        return list(self.examples)

    def create_example(self, *, inputs, outputs, metadata, dataset_id):
        self.calls.append(("create_example", metadata["case_id"]))
        self.examples.append(SimpleNamespace(id=uuid.uuid4(), inputs=inputs, outputs=outputs, metadata=metadata))

    def update_example(self, example_id, *, inputs, outputs, metadata):
        self.calls.append(("update_example", metadata["case_id"]))
        example = next(e for e in self.examples if e.id == example_id)
        example.inputs, example.outputs, example.metadata = inputs, outputs, metadata


def example(case):
    inputs, outputs, metadata = run_evals.example_of(case)
    return SimpleNamespace(id=uuid.uuid4(), inputs=inputs, outputs=outputs, metadata=metadata)


def test_a_new_dataset_gets_one_example_per_case_in_order():
    client = FakeClient()

    examples = run_evals.sync_dataset(client, "evals", [MRI, GENERIC], "Coverage evals")

    assert client.calls == [("create_dataset", "evals"), ("create_example", "mri"), ("create_example", "generic")]
    assert [e.metadata["case_id"] for e in examples] == ["mri", "generic"]
    assert examples[0].inputs == {"question": "Is an MRI covered?"}
    assert examples[0].outputs == {"route": "GRAPH", "facts": [["25%"]], "forbid": ["$250"]}


def test_only_changed_cases_are_updated_and_stale_examples_kept():
    stale = example({"id": "retired", "question": "Old?"})
    client = FakeClient([example(MRI), example({**GENERIC, "facts": [["$5"]]}), stale])

    examples = run_evals.sync_dataset(client, "evals", [MRI, GENERIC], None)

    assert client.calls == [("update_example", "generic")]
    assert examples[1].outputs["facts"] == [["$3"]]
    assert stale in client.examples


def scores(outputs, case):
    return {r["key"]: (r["score"], r.get("comment")) for r in run_evals.scores(outputs, case)["results"]}


def test_an_answer_is_scored_on_route_facts_and_forbidden_strings():
    wrong = {"status": 200, "seconds": 2.0, "data": {
        "routing_path_taken": "Vector Fallback Path (ChromaDB)", "final_response": "A $250 copay."}}

    assert scores(wrong, MRI) == {
        "passed": (0, None), "route": (0, "HANDBOOK"), "facts": (0, "missing: 25%"), "no_forbidden": (0, "found: $250")}
    right = {"status": 200, "data": {"routing_path_taken": "Graph Ontology Path (Neo4j)", "final_response": "25%."}}
    assert scores(right, MRI)["passed"] == (1, None)


def test_a_failed_request_scores_zero():
    assert scores({"status": 0, "data": {"detail": "ConnectionRefusedError"}}, MRI)["passed"] == (0, None)


def test_experiment_rows_become_the_reports_results_numbered_per_case():
    def row(case, answer):
        outputs = {"status": 200, "seconds": 1.5,
                   "data": {"routing_path_taken": "Graph Ontology Path (Neo4j)", "final_response": answer}}
        return {"example": example(case), "run": SimpleNamespace(outputs=outputs)}

    results = run_evals.results_of(
        [row(MRI, "25%"), row(GENERIC, "$3"), row(MRI, "no idea"), {"example": example(MRI),
                                                                    "run": SimpleNamespace(outputs=None)}],
        [MRI, GENERIC])

    assert [(r["id"], r["run"], r["passed"]) for r in results] == [
        ("generic", 1, False), ("mri", 1, True), ("mri", 2, False), ("mri", 3, False)]
    assert results[3]["route"] == "ERROR"
    assert results[1]["seconds"] == 1.5
