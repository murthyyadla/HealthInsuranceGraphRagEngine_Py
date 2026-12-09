"""Member tokens (real RS256 signatures, keys from a local JWKS endpoint) and the FHIR record (against a
fake FHIR server)."""

import json
import time

import httpx
import pytest

from myhealthinsure.adapter.auth.member_jwt import MemberJwtVerifier
from myhealthinsure.adapter.fhir.member_record import FhirMemberHealthRecord
from myhealthinsure.domain.errors import (
    AuthenticationError,
    MemberRecordUnavailableError,
    TokenVerificationUnavailableError,
)
from tests.support.jwt_support import AUDIENCE, ISSUER, OTHER_KEY, JwksServer, claims, sign, sign_hs256


@pytest.fixture(scope="module")
def jwks():
    server = JwksServer()
    yield server
    server.close()


def verifier(url):
    return MemberJwtVerifier(url, ["RS256"], 2.0, ISSUER, AUDIENCE, 0)


def test_a_valid_token_yields_member_and_plan(jwks):
    member = verifier(jwks.url).verify(sign(claims()))
    assert (member.member_id, member.plan_id) == ("M-1001", "PPO-GOLD")


@pytest.mark.parametrize("name,token", [
    ("wrong-signer", lambda: sign(claims(), OTHER_KEY)),
    ("expired", lambda: sign(claims(exp=int(time.time()) - 60))),
    ("no-exp", lambda: sign(claims(exp=None))),
    ("wrong-issuer", lambda: sign(claims(iss="https://evil.example.test/"))),
    ("wrong-audience", lambda: sign(claims(aud="another-api"))),
    ("no-member_id", lambda: sign(claims(member_id=None))),
    ("no-plan_id", lambda: sign(claims(plan_id=None))),
    ("blank-plan_id", lambda: sign(claims(plan_id="  "))),
    ("hs256-downgrade", lambda: sign_hs256(claims())),
    ("garbage", lambda: "not-a-jwt"),
])
def test_untrustworthy_tokens_are_rejected(jwks, name, token):
    with pytest.raises(AuthenticationError):
        verifier(jwks.url).verify(token())


def test_an_unreachable_jwks_endpoint_is_unavailable_not_invalid():
    with pytest.raises(TokenVerificationUnavailableError):
        verifier("http://127.0.0.1:1/jwks.json").verify(sign(claims()))


def test_an_unknown_algorithm_is_refused_at_startup():
    with pytest.raises(ValueError):
        MemberJwtVerifier("http://127.0.0.1:1/jwks.json", ["RS999"])


# --- FHIR -------------------------------------------------------------------------------------------

SYSTEM = "urn:myhealthinsure:member"
PATIENT = {"resourceType": "Bundle", "entry": [{"resource": {"resourceType": "Patient", "id": "1127728"}}]}
NO_PATIENT = {"resourceType": "Bundle", "total": 0}
TWO_PATIENTS = {"resourceType": "Bundle", "entry": [{"resource": {"id": "1"}}, {"resource": {"id": "2"}}]}
ACTIVE = {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-clinical", "code": "active"}]}
RESOLVED = {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-clinical", "code": "resolved"}]}
CONDITIONS = {"resourceType": "Bundle", "entry": [
    {"resource": {"resourceType": "Condition", "clinicalStatus": ACTIVE, "code": {"coding": [
        {"system": "http://hl7.org/fhir/sid/icd-10-cm", "code": "M23.26"},
        {"system": "http://snomed.info/sct", "code": "239720000"}]}}},
    {"resource": {"resourceType": "Condition", "clinicalStatus": RESOLVED, "code": {"coding": [
        {"system": "http://hl7.org/fhir/sid/icd-10-cm", "code": "S83.2"}]}}},
    {"resource": {"resourceType": "Condition", "clinicalStatus": ACTIVE, "code": {"coding": [
        {"system": "http://hl7.org/fhir/sid/icd-10-cm", "code": "M23.26; DROP"},
        {"system": "http://hl7.org/fhir/sid/icd-10", "code": "e11.9"}]}}},
]}


class FakeFhir:
    def __init__(self, patients, conditions=CONDITIONS, status=200, raw=None, error=None):
        self.requests: list[str] = []
        self.patients, self.conditions, self.status, self.raw, self.error = patients, conditions, status, raw, error

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request.url.raw_path.decode())
        if self.error:
            raise self.error
        if self.raw is not None:
            return httpx.Response(self.status, text=self.raw)
        body = self.patients if "/Patient" in request.url.path else self.conditions
        return httpx.Response(self.status, text=json.dumps(body))

    def record(self):
        return FhirMemberHealthRecord("http://fhir.test/fhir/", SYSTEM, 2.0, httpx.MockTransport(self.handle))


def test_returns_the_validated_icd10_codes_of_the_members_active_conditions():
    fhir = FakeFhir(PATIENT)

    assert fhir.record().active_condition_codes("M-1001") == ["M23.26", "E11.9"]
    assert fhir.requests == [
        "/fhir/Patient?identifier=urn%3Amyhealthinsure%3Amember%7CM-1001&_elements=id",
        "/fhir/Condition?subject=Patient/1127728&clinical-status=active&_elements=code,clinicalStatus&_count=100",
    ]


def test_a_member_id_cannot_add_query_parameters():
    fhir = FakeFhir(NO_PATIENT)
    fhir.record().active_condition_codes("M-1&_id=other")

    [request] = fhir.requests
    assert "M-1%26_id%3Dother" in request
    assert "&_id=" not in request


def test_a_member_without_a_patient_has_no_conditions():
    fhir = FakeFhir(NO_PATIENT)
    assert fhir.record().active_condition_codes("M-1001") == []
    assert len(fhir.requests) == 1


@pytest.mark.parametrize("fhir", [
    FakeFhir(TWO_PATIENTS),
    FakeFhir(PATIENT, status=500),
    FakeFhir(PATIENT, raw="<html>maintenance</html>"),
    FakeFhir(PATIENT, error=httpx.ReadTimeout("slow")),
    FakeFhir({"resourceType": "Bundle", "entry": [{"resource": {"id": "../Patient?x=1"}}]}),
], ids=["ambiguous", "server-error", "not-a-bundle", "timeout", "invalid-patient-id"])
def test_an_unusable_record_is_unavailable(fhir):
    with pytest.raises(MemberRecordUnavailableError):
        fhir.record().active_condition_codes("M-1001")
