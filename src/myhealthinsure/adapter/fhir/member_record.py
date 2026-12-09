"""Reads a member's active conditions from a FHIR R4 server."""

from __future__ import annotations

import logging
import re
import time
from typing import Any
from urllib.parse import quote

import httpx

from myhealthinsure.domain.errors import MemberRecordUnavailableError
from myhealthinsure.domain.ports import MemberHealthRecord
from myhealthinsure.log import kv

log = logging.getLogger(__name__)

ICD10_CM = "http://hl7.org/fhir/sid/icd-10-cm"
ICD10 = "http://hl7.org/fhir/sid/icd-10"
CLINICAL_STATUS = "http://terminology.hl7.org/CodeSystem/condition-clinical"
RESOURCE_ID = re.compile(r"[A-Za-z0-9\-.]{1,64}")
"""A FHIR resource id (FHIR R4 "id" datatype)."""
ICD10_CODE = re.compile(r"[A-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?")
"""An ICD-10(-CM) code: letter, two characters, then an optional dot and up to four more."""
MAX_CONDITIONS = 100


class FhirMemberHealthRecord(MemberHealthRecord):
    """The Patient whose identifier is the member id (in ``identifier_system``), then that patient's
    active Conditions. Only ICD-10-CM codes are read from the responses, and each is validated before it
    is returned; everything else in the resources is ignored. Both requests are read-only searches with
    a timeout (seconds)."""

    def __init__(self, base_url: str, identifier_system: str, timeout: float,
                 transport: httpx.BaseTransport | None = None) -> None:
        self._base_url = base_url.rstrip("/")
        self._identifier_system = identifier_system
        self._http = httpx.Client(
            timeout=timeout, headers={"Accept": "application/fhir+json"}, transport=transport)

    def active_condition_codes(self, member_id: str) -> list[str]:
        started = time.monotonic()
        # Encode the identifier whole, so a member id can't add query parameters.
        identifier = quote(f"{self._identifier_system}|{member_id}", safe="")
        patient_ids = ids(self._search(f"/Patient?identifier={identifier}&_elements=id"))
        if not patient_ids:
            log.info("No FHIR patient for the member")
            return []
        if len(patient_ids) > 1:
            raise MemberRecordUnavailableError(f"{len(patient_ids)} FHIR patients share the member's identifier")
        conditions = self._search(
            f"/Condition?subject=Patient/{patient_ids[0]}&clinical-status=active"
            f"&_elements=code,clinicalStatus&_count={MAX_CONDITIONS}")
        codes = active_icd10_codes(conditions)
        log.info("FHIR member record read",
                 extra=kv(active_conditions=len(codes), elapsed_ms=int((time.monotonic() - started) * 1000)))
        return codes

    def _search(self, path_and_query: str) -> dict[str, Any]:
        try:
            response = self._http.get(self._base_url + path_and_query)
            response.raise_for_status()
            bundle = response.json()
        except (httpx.HTTPError, ValueError) as e:
            raise MemberRecordUnavailableError(f"FHIR search failed: {type(e).__name__}") from e
        if not isinstance(bundle, dict) or bundle.get("resourceType") != "Bundle":
            raise MemberRecordUnavailableError("FHIR search did not return a Bundle")
        return bundle

    def close(self) -> None:
        self._http.close()


def _entries(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    entries = bundle.get("entry")
    return [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _codings(element: Any) -> list[dict[str, Any]]:
    codings = element.get("coding") if isinstance(element, dict) else None
    return [c for c in codings if isinstance(c, dict)] if isinstance(codings, list) else []


def ids(bundle: dict[str, Any]) -> list[str]:
    """The validated ids of a search Bundle's resources."""
    result = []
    for entry in _entries(bundle):
        resource = entry.get("resource")
        resource_id = _text(resource.get("id")) if isinstance(resource, dict) else ""
        if not RESOURCE_ID.fullmatch(resource_id):
            raise MemberRecordUnavailableError("FHIR resource with an invalid id")
        result.append(resource_id)
    return result


def active_icd10_codes(bundle: dict[str, Any]) -> list[str]:
    """The ICD-10 codes of a Condition Bundle's active conditions. The server's clinical-status filter is
    checked again here, in case it was ignored; malformed codes are skipped."""
    codes: dict[str, None] = {}
    for entry in _entries(bundle):
        condition = entry.get("resource")
        if not isinstance(condition, dict) or condition.get("resourceType") != "Condition":
            continue
        if not _is_active(condition):
            continue
        for coding in _codings(condition.get("code")):
            code = _text(coding.get("code")).strip().upper()
            if _text(coding.get("system")) in (ICD10_CM, ICD10) and ICD10_CODE.fullmatch(code):
                codes[code] = None
    return list(codes)


def _is_active(condition: dict[str, Any]) -> bool:
    return any(
        _text(coding.get("system")) == CLINICAL_STATUS and coding.get("code") == "active"
        for coding in _codings(condition.get("clinicalStatus"))
    )
